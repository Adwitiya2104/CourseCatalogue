from fastapi import FastAPI
from pydantic import BaseModel, Field
import asyncio
from contextlib import asynccontextmanager
from typing import List, AsyncGenerator
from langchain_community.llms import Ollama
from langchain_core.output_parsers import JsonOutputParser
from rag3 import CourseEmbeddingEngine, LLM_PARSING_PROMPT, LLM_PARSING_SCHEMA, QUERY_REFINEMENT_PROMPT, RAG_SYSTEM_PROMPT, FINAL_RAG_PROMPT

LOCAL_SLM_MODEL = "mistral"
llm = Ollama(model=LOCAL_SLM_MODEL)

class QueryRequest(BaseModel):
    query: str = Field(..., example="Show me 4 credits electives in AI ethics.")

class QueryResponse(BaseModel):
    answer: str = Field(..., example="The elective you are looking for is CS 450: AI Ethics & Governance.")
    source_codes: List[str] = Field(None, description="Course codes used as source context.")


app = FastAPI(title="SLM Course Catalog RAG API")


@asynccontextmanager
async def lifespan(app: 'FastAPI') -> AsyncGenerator[None, None]:
    """
    Handles startup and shutdown events for the FastAPI application.
    Initializes global resources before yielding control to the application.
    """

    global retriever
    retriever = CourseEmbeddingEngine() 
    
    global llm, llm_parser
    llm = Ollama(model=LOCAL_SLM_MODEL)
    llm_parser = LLM_PARSING_PROMPT | llm | JsonOutputParser()
    
    yield



@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    query = request.query
    
    try:
        parsed_intent = llm_parser.invoke({"query": query})
        
        search_query = parsed_intent.get("search_query", query)
        filters = parsed_intent.get("filters", {})
        is_multi_step = parsed_intent.get("is_multi_step", False)
        
        filters = {k: v for k, v in filters.items() if v not in [None, '', {}]}
        
    except Exception as e:
        print(f"Parsing failed: {e}. Falling back to keyword search.")
        search_query = query
        filters = {}
        is_multi_step = False

    retrieved_courses_step1 = retriever.search(search_query, filters=filters, top_k=3)
    
    source_codes = [c['course_code'] for c in retrieved_courses_step1]
    context_step1 = "\n---\n".join([c["context"] for c in retrieved_courses_step1])
    final_context = context_step1
    
    if is_multi_step and retrieved_courses_step1:
        
        refinement_chain = QUERY_REFINEMENT_PROMPT | llm
        new_query = refinement_chain.invoke({"original_question": query, "context": context_step1}).strip()

        retrieved_courses_step2 = retriever.search(new_query, top_k=1)
        source_codes.extend([c['course_code'] for c in retrieved_courses_step2])
        context_step2 = "\n---\n".join([c["context"] for c in retrieved_courses_step2])
        
        final_context = f"{context_step1}\n\n--- SECOND SEARCH CONTEXT ---\n\n{context_step2}"
        
    final_chain = FINAL_RAG_PROMPT | llm
    
    response_text = final_chain.invoke({"question": query, "context": final_context})

    return QueryResponse(answer=response_text, source_codes=list(set(source_codes)))