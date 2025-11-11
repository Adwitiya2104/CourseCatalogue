from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import asyncio
from contextlib import asynccontextmanager
from typing import List, AsyncGenerator
from langchain_community.llms import Ollama
from langchain_core.output_parsers import JsonOutputParser
from rag3 import CourseEmbeddingEngine, LLM_PARSING_PROMPT, LLM_PARSING_SCHEMA, QUERY_REFINEMENT_PROMPT, RAG_SYSTEM_PROMPT, FINAL_RAG_PROMPT

LOCAL_SLM_MODEL = "mistral"
retriever: CourseEmbeddingEngine = None
llm: Ollama = None
llm_parser: JsonOutputParser = None

class QueryRequest(BaseModel):
    query: str = Field(..., example="Show me 3 credits electives in AI ethics.")

class QueryResponse(BaseModel):
    answer: str = Field(..., example="The elective you are looking for is CS 450: AI Ethics & Governance.")
    source_codes: List[str] = Field(None, description="Course codes used as source context.")


@asynccontextmanager
async def lifespan(app: 'FastAPI') -> AsyncGenerator[None, None]:
    global retriever, llm, llm_parser
    try:
        retriever = CourseEmbeddingEngine() 
        llm = Ollama(model=LOCAL_SLM_MODEL)
        llm_parser = LLM_PARSING_PROMPT | llm | JsonOutputParser()
        print("--- RAG components initialized successfully ---")
    except Exception as e:
        print(f"FATAL ERROR during startup: {e}")
        raise
    
    print("--- Startup complete. Application is ready to receive requests. ---")
    
    yield

app = FastAPI(title="SLM Course Catalog RAG API", lifespan=lifespan)

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    query = request.query
    
    try:
        try:
            parsed_intent = llm_parser.invoke({"query": query})
            
            search_query = parsed_intent.get("search_query", query)
            filters = parsed_intent.get("filters", {})
            is_multi_step = parsed_intent.get("is_multi_step", False)
            
            filters = {k: v for k, v in filters.items() if v not in [None, '', {}]}
            print(f"Parsed Intent: search_query='{search_query}', filters={filters}, multi_step={is_multi_step}")

        except Exception as e:
            print(f"Parsing failed: {e}. Falling back to keyword search.")
            search_query = query
            filters = {}
            is_multi_step = False

        print("Step 1: Initial retrieval...")
        retrieved_courses_step1 = retriever.search(search_query, filters=filters, top_k=3)
        
        if not retrieved_courses_step1:
            print("Step 1: No results found.")
            return QueryResponse(answer="I couldn't find any courses matching that description.", source_codes=[])

        source_codes = [c['course_code'] for c in retrieved_courses_step1]
        context_step1 = "\n---\n".join([c["context"] for c in retrieved_courses_step1])
        final_context = context_step1
        print(f"Step 1: Found {len(source_codes)} sources: {source_codes}")
        
        if is_multi_step and retrieved_courses_step1:
            print("Step 2: Multi-hop triggered.")
            
            refinement_chain = QUERY_REFINEMENT_PROMPT | llm
            new_query = refinement_chain.invoke({"original_question": query, "context": context_step1}).strip()
            print(f"Step 2: Refined query: {new_query}")

            retrieved_courses_step2 = retriever.search(new_query, top_k=1)
            
            if retrieved_courses_step2:
                context_step2 = "\n---\n".join([c["context"] for c in retrieved_courses_step2])
                final_context = f"{context_step1}\n\n--- SECOND SEARCH CONTEXT ---\n\n{context_step2}"
                
                step2_codes = [c['course_code'] for c in retrieved_courses_step2]
                source_codes.extend(step2_codes)
                print(f"Step 2: Found {len(step2_codes)} additional sources: {step2_codes}")
            else:
                print("Step 2: No results found for refined query.")

        print("Step 3: Generating final answer...")
        final_chain = FINAL_RAG_PROMPT | llm
        
        response_text = final_chain.invoke({"question": query, "context": final_context})
        print(f"Step 3: Answer generated.")

        return QueryResponse(answer=response_text, source_codes=list(set(source_codes)))
    
    except Exception as e:
        print(f"CRITICAL ERROR in process_query: {e}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")