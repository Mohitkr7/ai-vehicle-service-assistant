from dataclasses import dataclass, field
from typing import List


@dataclass
class Message:
    """A single message in the conversation."""
    role: str    # "user" or "assistant"
    content: str


@dataclass
class ConversationMemory:
    """
    Stores conversation history for a single session.
    
    Why do we need this?
    - Users ask follow-up questions
    - AI needs context from previous messages
    - Makes conversations feel natural
    """
    messages: List[Message] = field(default_factory=list)
    max_messages: int = 10  # Keep last 10 messages

    def add_user_message(self, content: str) -> None:
        """Add a user message to history."""
        self.messages.append(Message(role="user", content=content))
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        """Add an assistant message to history."""
        self.messages.append(Message(role="assistant", content=content))
        self._trim()

    def get_history(self) -> List[dict]:
        """
        Get conversation history as a list of dicts.
        Format matches what LLMs expect.
        """
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.messages
        ]

    def get_context_string(self) -> str:
        """
        Get conversation history as a readable string.
        Used to inject into RAG prompt for context.
        """
        if not self.messages:
            return ""

        lines = ["Previous conversation:"]
        for msg in self.messages:
            prefix = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{prefix}: {msg.content}")

        return "\n".join(lines)

    def _trim(self) -> None:
        """Keep only the last max_messages messages."""
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def clear(self) -> None:
        """Clear all conversation history."""
        self.messages = []

    @property
    def is_empty(self) -> bool:
        """Check if there is any conversation history."""
        return len(self.messages) == 0


class MemoryManager:
    """
    Manages conversation memory for multiple sessions.
    
    Each user session gets its own ConversationMemory.
    Sessions are identified by a session_id string.
    """

    def __init__(self):
        # Dictionary mapping session_id to ConversationMemory
        self._sessions: dict[str, ConversationMemory] = {}

    def get_or_create(self, session_id: str) -> ConversationMemory:
        """Get existing memory for a session or create new one."""
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationMemory()
        return self._sessions[session_id]

    def clear_session(self, session_id: str) -> None:
        """Clear memory for a specific session."""
        if session_id in self._sessions:
            del self._sessions[session_id]

    def get_active_sessions(self) -> int:
        """Return number of active sessions."""
        return len(self._sessions)