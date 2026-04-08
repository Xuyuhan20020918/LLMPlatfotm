import json
import asyncio
import re
import os

from openai import AsyncOpenAI


class Deepseek:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key="sk-560a3bb382144489badeacae81e09c05",
            base_url="https://api.deepseek.com"
        )

    async def chat(self, prompt: str):
        # 强制 JSON 模式：要求模型必须返回合法的 JSON 对象
        response =  await self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": ""},
                {"role": "user", "content": prompt},
            ],
            max_tokens=4096,
            temperature=0.1 # 降低随机性，保证稳定性
        )
        return response.choices[0].message.content.strip()


class ExtractFact:
    def __init__(self):
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.project_root = os.path.dirname(self.current_dir)
        self.prompts = self._load_prompt(os.path.join(self.project_root, 'prompts/extract_fact_prompt.txt'))
        self.model = Deepseek()
        self.global_fact_id = 1

    def _load_prompt(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except FileNotFoundError:
            print(f"错误：未找到提示词文件 {path}")
            return ""  # 或者设置一个默认值

    def _clean_json_text(self, text: str):
        """彻底清洗 Markdown 标识符"""
        text = re.sub(r'^```json\s*', '', text, flags=re.I | re.M)
        text = re.sub(r'^```\s*', '', text, flags=re.I | re.M)
        text = re.sub(r'```$', '', text, flags=re.I | re.M)
        return text.strip()

    async def _extract_one(self, chunk_obj: dict):
        """直接调用 API 请求"""
        # 构建 Prompt
        user_prompt = self.prompts.replace("{input}", chunk_obj["chunk_content"])

        try:
            # 直接使用 model 的异步调用（如果你的 deepseek 类还没写异步，先用同步配合 run_in_executor）
            # 这里演示直接调用
            raw_res = await self.model.chat(user_prompt)
            return {
                "chunk_id": chunk_obj["chunk_id"],
                "chunk_content": chunk_obj["chunk_content"],
                "url": chunk_obj["url"],
                "raw_json": self._clean_json_text(raw_res)
            }
        except Exception as e:
            print(f"API 请求失败: {e}")
            return None

    def _parse_facts(self, json_str: str):
        """解析并纠正字段名"""
        try:
            data = json.loads(json_str)
            # 获取列表，兼容 "facts" 键或直接是列表的情况
            facts_list = data.get("facts", []) if isinstance(data, dict) else data

            refined = []
            for f in facts_list:
                # 自动映射字段：兼容 content/fact_content 和 describe/fact_describe
                content = f.get("content") or f.get("fact_content") or ""
                describe = f.get("describe") or f.get("fact_describe") or ""
                if content:
                    refined.append({"content": content, "describe": describe})
            return refined
        except:
            return []

    async def main(self, jsonl_path: str, save_path: str):
        tasks = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                chunk_obj = json.loads(line)
                tasks.append(self._extract_one(chunk_obj))

        print(f"🚀 正在通过 DeepSeek API 抽取 {len(tasks)} 个切片...")
        results = await asyncio.gather(*tasks)

        all_lines = []
        for res in results:
            if not res: continue

            parsed_facts = self._parse_facts(res["raw_json"])
            for f in parsed_facts:
                all_lines.append({
                    "chunk_id": res["chunk_id"],
                    "chunk_content": res["chunk_content"],
                    "fact_id": self.global_fact_id,
                    "fact_content": f["content"],
                    "fact_describe": f["describe"]
                })
                self.global_fact_id += 1

        with open(save_path, 'w', encoding='utf-8') as f:
            for line in all_lines:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

        print(f"✅ 成功抽取 {len(all_lines)} 条事实！")
        return all_lines

if __name__ == "__main__":
    worker = ExtractFact()
    asyncio.run(worker.main(r'D:\LLMPlatform\my_component\my_rag\data\cache\chunk_output.jsonl',r'D:\LLMPlatform\my_component\my_rag\data\cache\fact_output.jsonl'))