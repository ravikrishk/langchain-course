from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama


def main() -> None:
    information = """
    Elon Reeve Musk (born June 28, 1971) is a businessman and investor known for his key roles in space company SpaceX and automotive company Tesla, Inc. Other involvements include ownership of X (formerly Twitter) and his role in the founding of The Boring Company, xAI, Neuralink, and OpenAI.
    Musk's political activities, views, and statements have made him a polarizing figure, especially following the COVID-19 pandemic.
    """

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # Uses gemma4:26b's recommended defaults from `ollama show gemma4:26b`.
    # Start with reasoning=False for a fast check; flip to True to inspect thinking.
    llm = ChatOllama(
        model="gemma4:26b",
        temperature=1.0,
        top_k=64,
        top_p=0.95,
        num_ctx=2048,
        num_predict=512,  # Raise or set -1 if testing reasoning=True
        reasoning=False,
        validate_model_on_init=True,
    )

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})

    print(response.text)

    thoughts = response.additional_kwargs.get("reasoning_content", "")
    if thoughts:
        print(f"\n[Reasoning chars: {len(thoughts)}]")

    meta = response.response_metadata
    load_s = meta.get("load_duration", 0) / 1e9
    eval_count = meta.get("eval_count", 0)
    eval_s = meta.get("eval_duration", 0) / 1e9
    tps = eval_count / eval_s if eval_s > 0 else 0.0
    print(f"\n[Load: {load_s:.2f}s | Tokens: {eval_count} | Speed: {tps:.1f} tok/s]")


if __name__ == "__main__":
    main()