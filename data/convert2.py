import os
import json
import glob

def batch_convert_txt_to_jsonl(input_dir, output_file):
    all_txt_files = glob.glob(os.path.join(input_dir, '*.txt'))
    
    if not all_txt_files:
        print(f"在目录 '{input_dir}' 中没有找到任何 .txt 文件，请检查路径。")
        return

    valid_pairs = 0
    
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for file_path in all_txt_files:
            file_name = os.path.basename(file_path)
            try:
                with open(file_path, 'r', encoding='utf-8') as f_in:
                    content = f_in.read()
            except UnicodeDecodeError:
                print(f"⚠️ 编码错误：文件 {file_name} 不是 UTF-8 编码，已跳过。")
                continue

            # 使用 === 切分对话片段
            sessions = [s.strip() for s in content.split('===') if s.strip()]

            for session_idx, session in enumerate(sessions):
                lines = session.split('\n')
                turns = []
                current_role = None
                current_content = []

                # 第一步：把所有行解析成有序的角色块 (turns)
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue

                    # 匹配用户 A
                    if line.startswith(('A:', 'A：', 'A :', 'A ：')):
                        if current_role and current_content:
                            text = '\n'.join(current_content).replace('\\n', '\n')
                            turns.append({"role": current_role, "content": text})
                        current_role = 'user'
                        current_content = [line[2:].strip()]
                        
                    # 匹配助手 B
                    elif line.startswith(('B:', 'B：', 'B :', 'B ：')):
                        if current_role and current_content:
                            text = '\n'.join(current_content).replace('\\n', '\n')
                            turns.append({"role": current_role, "content": text})
                        current_role = 'assistant'
                        current_content = [line[2:].strip()]
                        
                    else:
                        if current_role:
                            current_content.append(line)

                # 压入最后一块
                if current_role and current_content:
                    text = '\n'.join(current_content).replace('\\n', '\n')
                    turns.append({"role": current_role, "content": text})

                # 第二步：严格的“一问一答”配对提取
                # 遍历所有角色块，只要发现 user 后面紧跟着 assistant，就将它们组合成绝对独立的一行
                for i in range(len(turns) - 1):
                    if turns[i]['role'] == 'user' and turns[i+1]['role'] == 'assistant':
                        single_turn_messages = [turns[i], turns[i+1]]
                        json_line = json.dumps({"messages": single_turn_messages}, ensure_ascii=False)
                        f_out.write(json_line + '\n')
                        valid_pairs += 1

    print("-" * 40)
    print("🚀 极致单轮转换流水线执行完毕！")
    print(f"✅ 成功提取独立的一问一答对：{valid_pairs} 个")
    print(f"输出文件位置：{output_file}")


# ---------------- 运行配置 ----------------
if __name__ == "__main__":
    INPUT_DIRECTORY = "D:\\推特数据爬取\\CyberGong\\data"  
    OUTPUT_JSONL = "D:\\推特数据爬取\\CyberGong\\data\\training_dataset_no_self_talking.jsonl" 

    if not os.path.exists(INPUT_DIRECTORY):
        os.makedirs(INPUT_DIRECTORY)
        print(f"已创建文件夹 '{INPUT_DIRECTORY}'。")
    else:
        batch_convert_txt_to_jsonl(INPUT_DIRECTORY, OUTPUT_JSONL)