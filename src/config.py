import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()



@dataclass
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", os.getenv("GEMINI_KEY", ""))
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: Optional[str] = os.getenv("OPENAI_BASE_URL", None)
    chat_model: str = os.getenv("CHAT_MODEL", "gemini-2.0-flash" if os.getenv("GEMINI_API_KEY") else "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-004" if os.getenv("GEMINI_API_KEY") else "text-embedding-3-small")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    dense_weight: float = float(os.getenv("DENSE_WEIGHT", "0.6"))
    sparse_weight: float = float(os.getenv("SPARSE_WEIGHT", "0.4"))
    data_dir: str = os.getenv("DATA_DIR", "/tmp/data" if os.getenv("VERCEL") else "data")

    def require_key(self) -> None:
        if self.gemini_api_key and not self.openai_api_key:
            self.openai_api_key = self.gemini_api_key
        
        # If key looks like a Gemini key or Gemini model is targeted, set Google OpenAI-compatible endpoint
        if (self.gemini_api_key or self.openai_api_key.startswith("AIza") or self.chat_model.startswith("gemini")) and not self.openai_base_url:
            self.openai_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

        if not self.openai_api_key and self.openai_base_url:
            self.openai_api_key = "ollama"
        elif not self.openai_api_key:
            self.openai_api_key = "fallback-key"


settings = Settings()


