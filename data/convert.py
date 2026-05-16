import os
import json
import glob

def batch_convert_txt_to_jsonl(input_dir, output_file):
    # 获取目录下所有的 .txt 文件
    input_dir = "D:\\推特数据爬取\\CyberGong\\data"
    all_txt_files = glob.glob(os.path.join(input_dir, '*.txt'))
    
    if not all_txt_files:
        print(f"在目录 '{input_dir}' 中没有找到任何 .txt 文件，请检查路径。")
        return

    valid_sessions = 0
    error_sessions = 0
    
    # 按照无系统提示词的策略，直接映射 User 和 Assistant
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for file_path in all_txt_files:
            file_name = os.path.basename(file_path)
            try:
                with open(file_path, 'r', encoding='utf-8') as f_in:
                    content = f_in.read()
            except UnicodeDecodeError:
                print(f"⚠️ 编码错误：文件 {file_name} 不是标准的 UTF-8 编码，已跳过。请确保用记事本另存为 UTF-8。")
                continue

            # 使用 === 切分对话片段
            sessions = [s.strip() for s in content.split('===') if s.strip()]

            for session_idx, session in enumerate(sessions):
                lines = session.split('\n')
                messages = []
                current_role = None
                current_content = []

                for line in lines:
                    line = line.strip()
                    if not line:
                        continue

                    # 防御性匹配：同时兼容半角、全角冒号，以及可能多敲的空格
                    if line.startswith(('A:', 'A：', 'A :', 'A ：')):
                        if current_role and current_content:
                            text = '\n'.join(current_content)
                            text = text.replace('\\n', '\n') # 兼容用户手敲的字符 "\n"
                            messages.append({"role": current_role, "content": text})
                        current_role = 'user'
                        current_content = [line[2:].strip()]
                        
                    elif line.startswith(('B:', 'B：', 'B :', 'B ：')):
                        if current_role and current_content:
                            text = '\n'.join(current_content)
                            text = text.replace('\\n', '\n')
                            messages.append({"role": current_role, "content": text})
                        current_role = 'assistant'
                        current_content = [line[2:].strip()]
                        
                    else:
                        # 如果没有 A/B 前缀，认定为上一段话的换行延续
                        if current_role:
                            current_content.append(line)

                # 将最后一段内容推入列表
                if current_role and current_content:
                    text = '\n'.join(current_content)
                    text = text.replace('\\n', '\n')
                    messages.append({"role": current_role, "content": text})

                # --- 严格的数据质检逻辑 ---
                if not messages:
                    continue

                # 验证 1：必须以 A (user) 开头，B (assistant) 结尾
                if messages[0]['role'] != 'user' or messages[-1]['role'] != 'assistant':
                    print(f"⚠️ 格式跳过：[{file_name}] 的第 {session_idx+1} 段对话。原因：未严格按照 A 提问开始、B 结束的逻辑。")
                    error_sessions += 1
                    continue
                
                # 验证 2：确保是交替对话（避免连续两个 user 或连续两个 assistant）
                is_valid_alternation = True
                for i in range(len(messages) - 1):
                    if messages[i]['role'] == messages[i+1]['role']:
                        is_valid_alternation = False
                        break
                
                if not is_valid_alternation:
                    print(f"⚠️ 格式跳过：[{file_name}] 的第 {session_idx+1} 段对话。原因：出现了连续两个 A 或连续两个 B，对话逻辑断裂。")
                    error_sessions += 1
                    continue

                # 通过质检，写入 JSONL
                json_line = json.dumps({"messages": messages}, ensure_ascii=False)
                f_out.write(json_line + '\n')
                valid_sessions += 1

    print("-" * 40)
    print("转换流水线执行完毕！")
    print(f"成功提取有效对话片段：{valid_sessions} 个")
    print(f"自动拦截不合规片段：{error_sessions} 个")
    print(f"输出文件位置：{output_file}")


# ---------------- 运行配置 ----------------
if __name__ == "__main__":
    # 将所有的语料 txt 文件放在一个名为 "raw_data" 的文件夹中
    INPUT_DIRECTORY = "D:\\推特数据爬取\\CyberGong\\data"  
    # 最终输出的训练集文件
    OUTPUT_JSONL = "D:\\推特数据爬取\\CyberGong\\data\\gongzhe_training_dataset.jsonl" 
    Output_dir = "D:\\推特数据爬取\\CyberGong\\data\\gongzhe_training_dataset.jsonl"

    # 如果输入文件夹不存在，自动创建它
    if not os.path.exists(INPUT_DIRECTORY):
        os.makedirs(INPUT_DIRECTORY)
        print(f"已自动创建文件夹 '{INPUT_DIRECTORY}'。请将所有收集到的 .txt 文件放入该文件夹后，重新运行此脚本。")
    else:
        batch_convert_txt_to_jsonl(Output_dir, OUTPUT_JSONL)