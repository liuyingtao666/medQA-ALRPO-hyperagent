from data_utils import MyDataset
from api_utils import api_handler
from string import punctuation
import argparse
import tqdm
import json
from utils import *
from datetime import datetime
from score import acc_compute
import time
import os

if __name__ == '__main__':
    # 直接固定好所有参数，避免在 Spyder 里读不到命令行参数报错
    args = argparse.Namespace(
        model_name='qwen2.5:1.5b', # 你的本地 Ollama 模型
        dataset_name='MedQA',
        dataset_dir='./datasets/MedQA/',
        start_pos=0,               # 从第 0 题开始
        end_pos=10,                 # 只跑到第 2 题（测试用）
        output_files_folder='./outputs/MedQA',
        method='base_direct',      # 最简单的直接作答模式，先跑通
        max_attempt_vote=3
    )

    print(f" 开始运行，当前模型: {args.model_name}, 方法: {args.method}")
    
    # 初始化大模型调用句柄
    handler = api_handler(args.model_name)
    
    # 加载测试集
    dataobj = MyDataset('test', args, traindata_obj=None)
    end_pos = len(dataobj) if args.end_pos == -1 else args.end_pos
    test_range = range(args.start_pos, end_pos)

    # 设置输出文件名
    output_time = datetime.now().strftime("%m%d_%H%M")
    safe_model_name = args.model_name.replace(':', '-')
    exact_output_file = f"{args.output_files_folder}/{safe_model_name}-{args.method}-{output_time}"
    
    fail = {'fail_clean': [], 'fail_try': []}
    start_time = time.time()
    
    # 开始循环题目
    for idx in tqdm.tqdm(test_range, desc=f"进度"):
        raw_sample = dataobj.get_by_idx(idx)
        question = raw_sample['question'] if raw_sample['question'][-1] in punctuation else raw_sample['question'] + '?'
        realqid = idx
        options = raw_sample['options']
        gold_answer = raw_sample['answer_idx']

        # 调用 utils.py 里的核心多智能体逻辑
        data_info, fail_clean, fail_try = fully_decode(idx, realqid, question, options, gold_answer, handler, args, dataobj)

        if fail_clean: fail['fail_clean'].append((realqid, question[:50]))
        if fail_try: fail['fail_try'].append((realqid, question[:50]))

        # 记录结果并保存
        record = json.dumps(data_info)
        if not os.path.exists(args.output_files_folder):
            os.makedirs(args.output_files_folder)
        with open(f'{exact_output_file}.jsonl', 'a', encoding='utf-8') as f:
            f.write(record + '\n')
            
    end_time = time.time()
    time_taken = end_time - start_time
    
    # 计算准确率
    acc_info = acc_compute(f'{exact_output_file}.jsonl')
    
    print("\n" + "="*40)
    print("🎉 运行结束！")
    print(f"准确率信息: {acc_info}")
    print("="*40)