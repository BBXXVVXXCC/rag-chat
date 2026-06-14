# build_kb.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import KNOWLEDGE_BASE_DIR
from src.main import RAGPipeline

def main():
    print("开始构建知识库...")

    pipeline = RAGPipeline()
    pipeline.build_knowledge_base(kb_dir=KNOWLEDGE_BASE_DIR, force_rebuild=True)

    print("\n知识库构建完成！")
    print(f"  - 小粒度chunk: {len([c for c in pipeline.all_chunks if c.get('granularity') == 'small'])}")
    print(f"  - 大粒度chunk: {len([c for c in pipeline.all_chunks if c.get('granularity') == 'large'])}")
    print(f"  - Q&A知识点: {len(pipeline.qa_pairs)} 对")

if __name__ == "__main__":
    main()
