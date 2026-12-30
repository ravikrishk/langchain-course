from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


def main() -> None:
    load_dotenv()
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    response = llm.invoke("Reply with: Gemini connection works!")
    print(response.content)


if __name__ == "__main__":
    main()
