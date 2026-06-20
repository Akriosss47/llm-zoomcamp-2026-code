from dotenv import load_dotenv
from groq import Groq
import os

load_dotenv()


INSTRUCTIONS = """
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers.

If the answer is not found in the context, respond with:
"I don't know."
"""


PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()



class RAGBase:
    """
    RAG system using Groq LLM.
    Works with lesson documents.
    """

    def __init__(
        self,
        index,
        llm_client=None,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model="llama-3.3-70b-versatile"
    ):

        self.index = index

        self.llm_client = llm_client or Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model



    def search(self, query, num_results=5):

        boost_dict = {
            "content": 3.0
        }

        filter_dict = {}

        results = self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

        return results



    def build_context(self, search_results):

        lines = []

        for doc in search_results:

            filename = doc.get(
                "filename",
                "Unknown"
            )

            section = doc.get(
                "section",
                ""
            )

            content = doc.get(
                "content",
                doc.get("text", "")
            )


            lines.append(
                f"""
File: {filename}
Section: {section}

{content}
"""
            )


        return "\n\n".join(lines)



    def build_prompt(self, query, search_results):

        context = self.build_context(
            search_results
        )


        return self.prompt_template.format(
            question=query,
            context=context
        )



    def llm(self, prompt):

        messages = [
            {
                "role": "system",
                "content": self.instructions
            },
            {
                "role": "user",
                "content": prompt
            }
        ]


        response = self.llm_client.chat.completions.create(

            model=self.model,

            messages=messages,

            temperature=0

        )


        return response



    def rag(self, query):

        search_results = self.search(query)


        prompt = self.build_prompt(
            query,
            search_results
        )


        response = self.llm(prompt)


        answer = response.choices[0].message.content


        return {
            "answer": answer,
            "usage": response.usage
        }