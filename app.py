from langchain_core.messages import HumanMessage
from routing import hr_graph


def main() -> None:
    thread_id = "local-hr-demo"
    print("HR assistant ready. Type 'exit' to quit.")

    while True:
        query = input("\nYou: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = hr_graph.invoke(
            {"messages": [HumanMessage(content=query)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        print(f"HR assistant: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
