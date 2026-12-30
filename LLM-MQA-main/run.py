from data_utils import MyDataset
from api_utils import api_handler
from string import punctuation
import argparse
import tqdm
import json
import random as py_random  # 改了名字，防止和 utils 里的 random 函数冲突
import os
from utils import *
from datetime import datetime
from score import acc_compute
import time

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='chatgpt')
    parser.add_argument('--dataset_name', default='MedQA')
    parser.add_argument('--dataset_dir', default='./datasets/MedMCQA/')
    parser.add_argument('--start_pos', type=int, default=21)
    parser.add_argument('--end_pos', type=int, default=50)
    parser.add_argument('--output_files_folder', default='./outputs/MedMCQA')
    parser.add_argument('--method', type=str, default='base_cot', choices=['base_cot_sc_fewshot','base_few_shot_cot','base_few_shot_direct','syn_verif', 'syn_only', 'anal_only', 'base_direct', 'base_cot', 'base_cot+SC'])
    parser.add_argument('--max_attempt_vote', type=int, default=3)
    
    # 新增：随机采样参数
    parser.add_argument('--random_sample', type=bool, default=True, help='是否随机采样数据集')
    parser.add_argument('--random_seed', type=int, default=40, help='随机种子，保证结果可复现')
    
    args = parser.parse_args()

    print(args)

    ### get handler
    if args.model_name in ['instructgpt', 'newinstructgpt', 'chatgpt', 'gpt4', 'ollama']: 
        handler = api_handler(args.model_name)
    else:
        try :
            handler = api_handler(args.model_name)
            if ':' in args.model_name:
                args.model_name = args.model_name.replace(":", "_")
        except:
            raise ValueError

    ### get dataobj
    dataobj = MyDataset('test', args, traindata_obj=None)
    
    ### set test range (核心修改点)
    end_pos = len(dataobj) if args.end_pos == -1 else args.end_pos
    num_samples = end_pos - args.start_pos
    
    if args.random_sample and num_samples > 0:
        # 使用随机种子打乱整个索引，然后取前 num_samples 个
        py_random.seed(args.random_seed)
        all_indices = list(range(len(dataobj)))
        py_random.shuffle(all_indices)
        # 从打乱后的索引中截取指定数量
        test_indices = all_indices[:num_samples]
        test_range = test_indices
        print(f"Random sampling enabled. Seed: {args.random_seed}. Sampling {num_samples} questions.")
    else:
        # 原有的顺序读取逻辑
        test_range = range(args.start_pos, end_pos)
        print(f"Sequential sampling. Range: {args.start_pos} to {end_pos}")

    ### set output_file_name
    output_time = datetime.now().strftime("%m%d_%H%M")
    exact_output_file = f"{args.output_files_folder}/{args.model_name}-{args.method}-{output_time}"
    print(exact_output_file)
    fail = {
        'fail_clean': [],
        'fail_try': [],
    }
    input_prompt = {}

    start_time = time.time()
    for idx in tqdm.tqdm(test_range, desc=f"{args.start_pos} ~ {end_pos}"):
        raw_sample = dataobj.get_by_idx(idx)
        question = raw_sample['question'] if raw_sample['question'][-1] in punctuation else raw_sample['question'] + '?'
        realqid = idx
        
        if args.dataset_name in ['MedQA', 'MedMCQA'] or 'MMLU' in args.dataset_name:
            options = raw_sample['options']
            gold_answer = raw_sample['answer_idx']
        elif args.dataset_name == 'PubMedQA':
            question = raw_sample['context'] + ' ' + question
            options = raw_sample['options']
            gold_answer = raw_sample['answer_idx']
        elif args.dataset_name in ['MedicationQA']:
            options = ''
            gold_answer = raw_sample['answer_idx']

        data_info, fail_clean, fail_try = fully_decode(idx, realqid, question, options, gold_answer, handler, args, dataobj)

        if fail_clean: fail['fail_clean'].append((realqid, question[:50]))
        if fail_try: fail['fail_try'].append((realqid, question[:50]))

        record = json.dumps(data_info)
        if not os.path.exists(args.output_files_folder):
            os.makedirs(args.output_files_folder)
        with open(f'{exact_output_file}.jsonl', 'a') as f:
            f.write(record + '\n')
            
    end_time = time.time()
    time_taken = end_time - start_time
    acc_info = acc_compute(f'{exact_output_file}.jsonl')
    # 修复了这里的变量名: exact_output_folder -> exact_output_file
    with open(f'{exact_output_file}.log', 'w') as f:
        fail_record = json.dumps(fail)
        acc_record = json.dumps(acc_info)
        f.write(str(args))
        t = f'[Time] {time_taken:.2f} seconds, average {time_taken/len(test_range):.2f} / question'
        f.write(t)
        f.write(fail_record)
        f.write(acc_record)