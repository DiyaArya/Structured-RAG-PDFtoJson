"""
agents/extraction_agent.py - LangChain React Agent for PDF form extraction.

The agent has access to:
  1. retrieve_chunks   – RAG retrieval from the FAISS index
  2. extract_fields    – Extract structured JSON from the full document
  3. validate_json     – Check and clean the extracted JSON
  4. query_field       – Answer a specific field question using RAG

The agent decides which tools to call based on the user's request.
"""
import json
import re
from typing import Any

from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.tools import Tool, tool
from langchain_core.language_models import BaseChatModel

from config import settings
from vector_store import vector_store_manager 
from pdf_processor import full_text   


# ── LLM Factory ──────────────────────────────────────────────────────────────

def _build_llm() -> BaseChatModel:
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=settings.anthropic_model,
            anthropic_api_key=settings.anthropic_api_key,
            temperature=0,
            max_tokens=4096,
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.openai_model,
            openai_api_key=settings.openai_api_key,
            temperature=0,
            max_tokens=4096,
        )


# ── Prompt ────────────────────────────────────────────────────────────────────

REACT_PROMPT = PromptTemplate.from_template("""
You are an expert document data extraction agent. Your job is to extract structured information
from PDF forms (college applications, government forms, medical forms, etc.) and return it as
clean, valid JSON.

You have access to the following tools:
{tools}

Use the following format STRICTLY:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: <your final answer here>

IMPORTANT RULES:
- When extracting fields, ALWAYS use the extract_fields tool first for comprehensive extraction.
- Use retrieve_chunks for targeted field lookups when needed.
- For JSON extraction tasks, your Final Answer MUST be valid JSON starting with {{ and ending with }}.
- Use null for missing or unclear values, never guess.
- Field names should be snake_case.
- Always include a "document_type" field identifying what kind of form this is.
- Always include a "extraction_confidence" field with value "high", "medium", or "low".

Begin!

Question: {input}
Thought: {agent_scratchpad}
""")


# ── Tool Builders (closure over doc context) ──────────────────────────────────

def build_tools(doc_id: str, pages: list[str]) -> list[Tool]:
    """Build tools bound to a specific document."""

    doc_full_text = full_text(pages)

    def retrieve_chunks(query: str) -> str:
        """Retrieve the most relevant chunks from the document for a given query."""
        try:
            chunks = vector_store_manager.similarity_search(doc_id, query, k=6)
            if not chunks:
                return "No relevant chunks found."
            result = []
            for i, chunk in enumerate(chunks, 1):
                meta = chunk.metadata
                result.append(
                    f"[Chunk {i} | Page {meta.get('page', '?')}]\n{chunk.page_content}"
                )
            return "\n\n".join(result)
        except Exception as e:
            return f"Error retrieving chunks: {str(e)}"

    def extract_fields(instruction: str) -> str:
        """
        Extract ALL structured fields from the document.
        Input: extraction instruction or field list hint.
        Returns: JSON string with all extracted fields.
        """
        llm = _build_llm()

        # Truncate if needed (most models handle ~128k tokens)
        text_sample = doc_full_text[:12000] if len(doc_full_text) > 12000 else doc_full_text

        system = """You are a precise data extraction AI. Extract ALL information from the document
and return it as a single valid JSON object. Rules:
- Use snake_case for all keys
- Use null for missing/unclear values  
- Always include: document_type, extraction_confidence
- Group related fields (e.g., "address": {"street": "...", "city": "...", "state": "..."})
- For lists (multiple entries), use JSON arrays
- Do NOT include markdown fences, only raw JSON
"""
        prompt = f"""{system}

EXTRACTION INSTRUCTION: {instruction}

DOCUMENT TEXT:
{text_sample}

Return ONLY a valid JSON object:"""

        response = llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        # Clean possible markdown
        content = re.sub(r"```json\s*", "", content)
        content = re.sub(r"```\s*", "", content)
        return content.strip()

    def validate_json(json_string: str) -> str:
        """
        Validate and clean a JSON string. Returns cleaned JSON or error message.
        """
        try:
            # Try to find JSON object within string
            match = re.search(r"\{.*\}", json_string, re.DOTALL)
            if match:
                json_string = match.group()
            parsed = json.loads(json_string)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError as e:
            return f"JSON validation error: {str(e)}. Raw content: {json_string[:500]}"

    def query_field(field_query: str) -> str:
        """
        Answer a specific question about a field in the document using RAG retrieval.
        Example input: "What is the student's date of birth?"
        """
        chunks = vector_store_manager.similarity_search(doc_id, field_query, k=4)
        if not chunks:
            return "No relevant information found for this field."
        context = "\n\n".join(c.page_content for c in chunks)

        llm = _build_llm()
        prompt = f"""Based ONLY on the following document text, answer this question precisely:
Question: {field_query}

Document text:
{context}

Answer (be concise and exact, use null if not found):"""
        response = llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)

    return [
        Tool(
            name="retrieve_chunks",
            func=retrieve_chunks,
            description=(
                "Retrieve the most relevant chunks from the PDF document for a specific query. "
                "Use this when you need to find specific information in the document. "
                "Input: a natural language query string."
            ),
        ),
        Tool(
            name="extract_fields",
            func=extract_fields,
            description=(
                "Extract ALL structured fields from the entire document and return as JSON. "
                "Use this as the PRIMARY tool for comprehensive data extraction. "
                "Input: extraction instruction or comma-separated list of fields to focus on."
            ),
        ),
        Tool(
            name="validate_json",
            func=validate_json,
            description=(
                "Validate and clean a JSON string. Use this after extract_fields to ensure "
                "the output is valid JSON. Input: the JSON string to validate."
            ),
        ),
        Tool(
            name="query_field",
            func=query_field,
            description=(
                "Answer a specific question about a single field in the document using RAG. "
                "Use this for targeted lookups of specific fields. "
                "Input: a natural language question about a specific field."
            ),
        ),
    ]


# ── Agent Builder ─────────────────────────────────────────────────────────────

def build_extraction_agent(doc_id: str, pages: list[str]) -> AgentExecutor:
    """
    Build and return a LangChain React AgentExecutor bound to a document.
    """
    llm = _build_llm()
    tools = build_tools(doc_id, pages)

    agent = create_react_agent(
        llm=llm,
        tools=tools,
        prompt=REACT_PROMPT,
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=8,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )


# ── Convenience Runner ────────────────────────────────────────────────────────

def run_extraction(
    doc_id: str,
    pages: list[str],
    user_message: str,
) -> dict[str, Any]:
    """
    Run the React agent and return:
      {
        "answer": <str>,          # agent's textual answer
        "extracted_json": <dict>, # parsed JSON if extraction happened
      }
    """
    agent = build_extraction_agent(doc_id, pages)

    # Default to full extraction if user just uploaded
    if not user_message.strip() or user_message.lower() in {
        "extract", "extract all", "extract data", "parse", "analyze"
    }:
        user_message = (
            "Extract ALL structured data from this form/document and return a comprehensive "
            "JSON object with every field you can find (name, contact info, dates, IDs, "
            "addresses, selections, signatures, etc.). Include document_type and "
            "extraction_confidence fields."
        )

    result = agent.invoke({"input": user_message})
    answer = result.get("output", "")

    # Try to parse JSON from the answer
    extracted_json = None
    try:
        match = re.search(r"\{.*\}", answer, re.DOTALL)
        if match:
            extracted_json = json.loads(match.group())
    except (json.JSONDecodeError, AttributeError):
        pass

    return {
        "answer": answer,
        "extracted_json": extracted_json,
    }
