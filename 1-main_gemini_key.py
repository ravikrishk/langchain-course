from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def main():
    load_dotenv()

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
        input_variables=["information"], template=summary_template
    )

    # Leave temperature unset so Gemini 3+/4 uses Google's recommended default (1.0)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.text)


if __name__ == "__main__":
    main()