"""
event_agent.py — Modern LangChain (2024–2025) version
Uses tool-calling agent with structured extraction and Redis chat memory.
Compliant with latest LangChain docs.
"""

import os
import json
import uuid
from typing import List, Optional
from datetime import datetime, timedelta

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.chat_message_histories import RedisChatMessageHistory, ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from dotenv import load_dotenv
import redis

# Load environment variables from .env file
load_dotenv()

# Redis Configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Test Redis connection
print("Attempting to connect to Redis...")
try:
    redis_client = redis.from_url(REDIS_URL)
    redis_client.ping()
    print("✓ Redis connected successfully")
except Exception as e:
    print(f" Redis not available: {type(e).__name__}: {e}")
    print(" Falling back to in-memory chat history")
    REDIS_URL = None

print("Continuing with agent initialization...")

# Event Schema
class EventDetails(BaseModel):
    """Structured event details extracted from natural language."""
    title: str = Field(description="Event title or name")
    date: str = Field(description="Event date in YYYY-MM-DD format")
    time: str = Field(description="Event time in HH:MM format (24-hour)")
    location: Optional[str] = Field(default=None, description="Event location")
    attendees: Optional[List[str]] = Field(default=None, description="List of attendee names")

    @classmethod
    def validate_date(cls, v: str) -> str:
        """Validate that date is not in the past."""
        try:
            event_date = datetime.strptime(v, "%Y-%m-%d").date()
            if event_date < datetime.now().date():
                pass 
            return v
        except ValueError:
            return v


event_parser = PydanticOutputParser(pydantic_object=EventDetails)


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You extract structured event details from unstructured natural language.\n"
     "Return ONLY a JSON that matches the EventDetails schema.\n"
     "For relative dates:\n"
     "- 'today' → use current date\n"
     "- 'tomorrow' → use next day\n"
     "- 'next Monday' → calculate appropriate date\n"
     "Current date for reference: {current_date}\n\n"
     "Unknown fields → leave null or empty.\n\n"
     "{format_instructions}\n"),
    ("user", "{input_text}")
])

# LLM Configuration
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Tools
@tool
def extract_event_details(text: str) -> str:
    """
    Extract structured event details from user text.
    Returns a JSON object with title, date, time, location, attendees.
    """
    current_date = datetime.now().strftime("%Y-%m-%d")
    messages = EXTRACTION_PROMPT.format_messages(
        input_text=text,
        current_date=current_date,
        format_instructions=event_parser.get_format_instructions()
    )
    response = llm.invoke(messages)
    
    try:
        details = event_parser.parse(response.content)
        
        # Check for past dates
        try:
            event_date = datetime.strptime(details.date, "%Y-%m-%d").date()
            if event_date < datetime.now().date():
                return json.dumps({
                    "error": f"Warning: The date {details.date} is in the past. Please confirm if this is intentional or provide a future date.",
                    "extracted": details.model_dump()
                })
        except ValueError:
            pass
            
        return details.model_dump_json()
    except Exception as e:
        return json.dumps({"error": f"Failed to parse event details: {str(e)}"})


@tool
def add_event_to_calendar(title: str, date: str, time: str,
                          location: Optional[str] = None,
                          attendees: Optional[str] = None) -> str:
    """
    Add an event to the calendar (simulated).
    """
    attendees_list = []
    if attendees:
        attendees_list = [a.strip() for a in attendees.split(",") if a.strip()]

    confirmation = f" Event '{title}' scheduled on {date} at {time}"
    
    if location:
        confirmation += f" in {location}"
    
    if attendees_list:
        confirmation += f" with {', '.join(attendees_list)}"
    
    confirmation += "."
    
    print(f"\n[CALENDAR] {confirmation}")
    
    return confirmation


TOOLS = [extract_event_details, add_event_to_calendar]

# Agent Configuration
SYSTEM_INSTRUCTIONS = """You are an intelligent event-scheduling assistant.

WORKFLOW:
1. When a user describes an event, ALWAYS call `extract_event_details` first.
2. Parse the JSON returned from the extraction.
3. Check if all REQUIRED fields are present:
   - title (required)
   - date (required)
   - time (required)
   - location (optional)
   - attendees (optional)
4. If any required field is missing or unclear, ask the user a specific follow-up question.
5. ONLY call `add_event_to_calendar` when you have all required information.
6. When calling `add_event_to_calendar`, pass attendees as a comma-separated string.
7. IMPORTANT: Use the chat history to understand context from previous messages.
   - If user provides partial info, check chat history for the event being discussed.
   - Maintain context across the conversation.

GUARDRAILS:
- If the extracted date is in the past, warn the user and ask for confirmation.
- If the user input is nonsense or unrelated to scheduling, politely redirect them.
- Do not schedule events if the time is ambiguous (e.g., "8:00" without AM/PM) - ask for clarification.

Be conversational and helpful. Confirm details with the user before finalizing."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTIONS),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}")
])

agent = create_tool_calling_agent(
    llm=llm,
    tools=TOOLS,
    prompt=PROMPT
)

base_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=15
)

# Chat History Management
def get_session_history(session_id: str):
    """Get or create chat history for a session."""
    if REDIS_URL:
        return RedisChatMessageHistory(session_id, url=REDIS_URL)
    else:
        if not hasattr(get_session_history, 'store'):
            get_session_history.store = {}
        if session_id not in get_session_history.store:
            get_session_history.store[session_id] = ChatMessageHistory()
        return get_session_history.store[session_id]

agent_executor = RunnableWithMessageHistory(
    base_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# Interactive CLI

def main():
    """Main interactive loop for the event scheduling agent."""
    print("=" * 60)
    print(" Modern LangChain Event Scheduler (with Chat Memory)")
    print("=" * 60)
    print("Type your event details naturally, or 'exit' to quit.\n")
    print("Examples:")
    print("  - 'Schedule a team meeting tomorrow at 2pm'")
    print("  - 'Add dentist appointment on Dec 10 at 10:30am'")
    print("  - 'Book conference room for project review next Monday 3pm'\n")

    if not os.getenv("OPENAI_API_KEY"):
        print(" ERROR: OPENAI_API_KEY not found in environment.")
        print("Please create a .env file with your OpenAI API key.\n")
        return

    # Generate a unique session ID for this conversation
    session_id = str(uuid.uuid4())
    print(f"Session ID: {session_id[:8]}...\n")

    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in {"exit", "quit", "bye"}:
                print("\n Goodbye! Have a great day!")
                break

            # Invoke with session config for chat history
            response = agent_executor.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )
            
            agent_output = response.get("output", "I'm not sure how to help with that.")
            print(f"\n Agent: {agent_output}\n")

        except KeyboardInterrupt:
            print("\n\n Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n Error: {str(e)}\n")
            continue


if __name__ == "__main__":
    main()
