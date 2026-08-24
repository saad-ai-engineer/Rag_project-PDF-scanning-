from ollama import chat


class LLMService:
    """
    Generates answers using a local Ollama model.
    """

    def __init__(self, model_name: str = "llama3.2:3b"):
        self.model_name = model_name

    def generate_answer(
        self,
        question: str,
        context: str
    ) -> str:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not context or not context.strip():
            raise ValueError("Context cannot be empty.")

        prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer cannot be found in the context, say:
"I could not find the answer in the provided document."

Do not use outside knowledge.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        response = chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]