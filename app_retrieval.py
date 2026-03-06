import argparse
import json

from src.app_graph_retriever import AppGraphRetriever


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--data_path", type=str, default="data/example.json", help="Path to app json data")
    build_parser.add_argument("--index_dir", type=str, default="import/app_retrieval", help="Path to store retrieval index")
    build_parser.add_argument("--embedding_model", type=str, default="", help="Optional sentence-transformers model name/path")
    build_parser.add_argument("--use_llm_triplets", action="store_true", help="Enable optional LLM triple extraction during build")
    build_parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", help="LLM model used only during build")
    build_parser.add_argument("--max_chunk_chars", type=int, default=220, help="Max chars per description chunk")

    query_parser = subparsers.add_parser("query")
    query_parser.add_argument("--index_dir", type=str, default="import/app_retrieval", help="Path to retrieval index")
    query_parser.add_argument("--query", type=str, required=True, help="User query")
    query_parser.add_argument("--top_k", type=int, default=5, help="Top k apps to return")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "build":
        retriever = AppGraphRetriever(index_dir=args.index_dir)
        retriever.build(
            data_path=args.data_path,
            embedding_model=args.embedding_model,
            use_llm_triplets=args.use_llm_triplets,
            llm_model=args.llm_model,
            max_chunk_chars=args.max_chunk_chars,
        )
        print(f"build completed, index saved at: {args.index_dir}")
    elif args.command == "query":
        retriever = AppGraphRetriever(index_dir=args.index_dir)
        retriever.load()
        results = retriever.search(args.query, top_k=args.top_k)
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
