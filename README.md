Event Scheduling Agent

Setup Instructions:
- Install Python 3.8 or higher
- Install Redis (optional, for chat memory) or use Docker: docker run -d -p 6379:6379 redis
- Create a virtual environment: python -m venv venv
- Activate the virtual environment:
  - Windows: venv\Scripts\activate
  - Mac/Linux: source venv/bin/activate
- Install dependencies: pip install -r requirements.txt
- Create a .env file with your API keys (see .env.example)

Running the Agent:
- Run the script: python event_agent.py
- Type 'exit' to quit the application

Example Interactions:

1. Simple Appointment:
   User: Book a dental appointment for me on July 20, 2025, at 10:00 AM.
   Agent: [Extracts details and schedules event]

2. Relative Date:
   User: Organize a project kickoff meeting next Monday at 9 AM.
   Agent: [Calculates date for next Monday and schedules]

3. Ambiguous Request (Guardrail):
   User: Schedule lunch at 8:00
   Agent: [Asks for clarification on AM/PM]

4. Context Awareness (Memory):
   User: Book a meeting next Friday at 2pm
   Agent: [Asks for location]
   User: Make it virtual
   Agent: [Schedules meeting with location 'virtual']

5. Past Date (Guardrail):
   User: Book a meeting for yesterday
   Agent: [Warns that date is in the past]
