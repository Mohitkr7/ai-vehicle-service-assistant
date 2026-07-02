from typing import List, Optional

import structlog
from groq import Groq

from vehicle_assistant.config import settings
from vehicle_assistant.core.memory import ConversationMemory

logger = structlog.get_logger(__name__)


class LLMGenerator:
    def __init__(self):
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model
        logger.info("generator.ready", model=self.model)

    def generate(
        self,
        question: str,
        context_chunks: List[dict],
        memory: Optional[ConversationMemory] = None,
    ) -> str:
        context = self._build_context(context_chunks)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert Vehicle Service Assistant. "
                    "Answer questions about vehicles using the provided context. "
                    "Be clear and helpful."
                ),
            }
        ]
        if memory and not memory.is_empty:
            messages.extend(memory.get_history())
        messages.append({
            "role": "user",
            "content": self._build_prompt(question, context),
        })
        logger.info("generator.generating", **{"question": question[:100], "context_chunks": len(context_chunks)})
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=512,
            temperature=0.1,
        )
        answer = response.choices[0].message.content
        logger.info("generator.complete", answer_length=len(answer))
        return answer

    def _build_context(self, chunks: List[dict]) -> str:
        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = chunk["metadata"].get("source", "Unknown")
            page = chunk["metadata"].get("page", "")
            sheet = chunk["metadata"].get("sheet", "")
            if page:
                source_label = f"{source} (page {page})"
            elif sheet:
                source_label = f"{source} (sheet: {sheet})"
            else:
                source_label = source
            content = chunk["content"][:300]
            context_parts.append(f"[Source {i}: {source_label}]\n{content}")
        return "\n\n".join(context_parts)

    def _build_prompt(self, question: str, context: str) -> str:
        return f"""Use the following information to answer the question.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
