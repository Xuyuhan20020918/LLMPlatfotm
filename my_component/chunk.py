import json
import re
import os
from docx import Document


class TextChunk:
    def __init__(self, text_url: list[str], chunk_size: int = 600, overlap: int = 100):
        """
        :param text_url: 文件路径列表
        :param chunk_size: 建议增加到 500-800，保留更多语义
        :param overlap: 重叠字符
        """
        self.text_url = text_url
        self.texts_type = self.type_list()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def type_list(self):
        return [text.split('.')[-1] for text in self.text_url]

    def _clean_content(self, text: str) -> str:
        """针对 OCR 文本的深度清洗"""
        # 1. 过滤页码标识符 ≦ N ≧
        text = re.sub(r'≦\s*\d+\s*≧', '', text)
        # 2. 过滤常见的 DOI 和日期噪音 (可选)
        text = re.sub(r'doi[:：]10\.\d+/.*', '', text)
        # 3. 将多个连续换行替换为单个换行
        text = re.sub(r'\n+', '\n', text)
        # 4. 去除特殊控制字符 (防止破坏 JSON)
        text = "".join(ch for ch in text if ch.isprintable() or ch in '\n\r\t')
        return text.strip()

    def chunking(self):
        """生成所有带有 ID 和清理后内容的 chunk"""
        all_chunks = []
        global_chunk_id = 1

        for i, url in enumerate(self.text_url):
            if not os.path.exists(url):
                print(f"⚠️ 文件不存在，跳过：{url}")
                continue

            print(f"📘 正在清洗并切片：{os.path.basename(url)}")

            # 获取原始文本
            if self.texts_type[i] == 'txt':
                with open(url, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            elif self.texts_type[i] == 'docx':
                doc = Document(url)
                content = "\n".join([p.text for p in doc.paragraphs])
            else:
                continue

            # 执行清洗
            clean_content = self._clean_content(content)
            content_length = len(clean_content)

            # 滑动窗口切片
            start = 0
            while start < content_length:
                end = start + self.chunk_size
                chunk_text = clean_content[start:end]

                all_chunks.append({
                    "chunk_id": global_chunk_id,
                    "chunk_content": chunk_text,
                    "url": url
                })

                global_chunk_id += 1
                start += (self.chunk_size - self.overlap)

                # 如果剩余长度太短（小于 overlap 的一半），就不再切了
                if start >= content_length - (self.overlap // 2):
                    break

        return all_chunks

    def main(self, save_path: str = r"./my_rag/data/cache/chunk_output.jsonl"):
        """执行切片并以健壮的格式保存"""
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        all_chunks = self.chunking()

        # 使用 ensure_ascii=False 保证中文不乱码，每行一个 JSON
        with open(save_path, 'w', encoding='utf-8') as f:
            for item in all_chunks:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"✅ 清洗完成！结果已保存至: {save_path}")
        print(f"📊 共生成 {len(all_chunks)} 个切片。")
        return all_chunks


if __name__ == "__main__":
    # 测试代码
    test_urls = [r"D:\LLMPlatform\test_txt\[OCR]_一种基于TMAS的射频系统测试性仿真应用技术_欧爱军_20260312_1851.txt"]
    worker = TextChunk(test_urls)
    worker.main()