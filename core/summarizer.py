from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import os 

def get_llm():
    return ChatMistralAI(model = "mistral-small-latest", mistral_api_key = os.getenv("MISTRAL_API_KEY"),temperature=0.3)


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 3000,
        chunk_overlap = 200
    )

    return splitter.split_text(transcript)

def summarize(transcript : str) -> str:
    llm = get_llm() # it initializes the Mistral LLM with the specified model and API key, and sets the temperature for response generation.

    map_prompt = ChatPromptTemplate.from_messages(
        [
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ]
    )

    map_chain = map_prompt | llm | StrOutputParser() # it creates a processing chain that takes the input text, applies the prompt to it, sends it to the LLM for summarization, and then parses the output into a string format.

    chunks = split_transcript(transcript)

    chunk_summaries = [map_chain.invoke({"text" : chunk}) for chunk in chunks] # it is a loop that iterates over each chunk of the transcript, applies the map_chain to generate a summary for that chunk, and collects all the individual summaries into a list.

    combined = "\n\n".join(chunk_summaries) # it combines all the individual chunk summaries into a single string, separating each summary with two newline characters for clarity.

    combined_prompt = ChatPromptTemplate.from_messages(
        [
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ]
    )

    combined_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | combined_prompt | llm | StrOutputParser()
    ) # it creates a processing chain that takes the combined summaries, formats them for the LLM, applies the prompt to generate a final summary, and parses the output into a string format.

    return combined_chain.invoke(combined) # it returns the final summarized text after processing the combined summaries through the LLM and the defined prompt, providing a concise overview of the entire meeting transcript. string

def generate_title(transcipt : str) -> str:
    llm = get_llm()

    

    title_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text":x}) | 
        ChatPromptTemplate.from_messages([
             (
                "system",
                "Based on the meeting transcript, generate a short professional meeting title "
                "(max 8 words). Only return the title, nothing else.",
            ),
            ("human", "{text}"),
        ])
        | llm
        |StrOutputParser()
    )

    return title_chain.invoke(transcipt[:2000]) # transcript ke 2000 characters ko hi title ke liye consider kar raha hai, kyunki title generate karne ke liye poora transcript zaruri nahi hota.




