# Agentic LinkedIn Content Studio

An AI-powered LinkedIn content generation application built using LangGraph, Google Gemini, Groq, and Tavily.

The application uses a stateful workflow to research topics, generate LinkedIn drafts, review and improve content, run parallel safety-risk checks, and request human approval before finalizing a post.

**[Live Demo](https://lnkd.in/gvXfHWec)**  
**[GitHub Repository](https://github.com/AnujMishra-coder/-Agentic-LinkedIn-Content-Studio)**

## Features

- **Live Web Research:** Integrates Tavily Search to retrieve relevant web information when current context is useful.
- **AI Content Generation:** Uses Google Gemini to generate LinkedIn post drafts.
- **AI Review and Revision:** Uses Groq GPT-OSS-120B to review drafts and provide improvement feedback.
- **Cyclic Review Workflow:** Repeats the writer-reviewer cycle up to three attempts.
- **Parallel Safety Checks:** Evaluates toxicity and tone, copyright risk, and cultural sensitivity through parallel graph branches.
- **Human-in-the-Loop:** Pauses the workflow for human approval or revision instructions.
- **Checkpointing:** Uses LangGraph's `MemorySaver` to maintain workflow state during an active session.
- **Streamlit Interface:** Provides a LinkedIn-style preview, reviewer feedback, safety-risk gauges, and revision controls.
- **FastAPI Backend:** Exposes REST endpoints for generating and reviewing posts.
- **Pydantic Validation:** Validates API request and response data.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Workflow Orchestration | LangGraph |
| LLM Framework | LangChain |
| Writer Model | Google Gemini (`gemini-3.5-flash`) |
| Reviewer Model | Groq (`openai/gpt-oss-120b`) |
| Safety Evaluation | Google Gemini |
| Web Search | Tavily Search |
| Frontend | Streamlit |
| Backend | FastAPI |
| Data Validation | Pydantic |
| Checkpointing | LangGraph MemorySaver |

## Architecture

The application uses a LangGraph `StateGraph` to coordinate the content generation and review workflow.

### Main workflow stages

**1. Writer Node**

- Receives the user's topic.
- Generates a LinkedIn post using Gemini.
- Uses Tavily Search through tool calling when recent information is useful.
- Produces a draft for review.

**2. Tool Node**

- Executes Tavily Search when the writer requests web research.
- Returns search results to the writer node.

**3. Draft Extraction Node**

Extracts the generated post text from the LLM response and stores it in the graph state.

**4. Reviewer Node**

Groq GPT-OSS-120B evaluates the draft based on:

- Opening hook.
- Clarity of the main takeaway.
- Readability and paragraph structure.
- Approximate word count.
- Professional tone.
- Closing question or call to action.

The reviewer returns an approval verdict or feedback for revision.

**5. Revision Loop**

If the reviewer rejects the draft, the workflow returns to the writer with the review feedback.

The AI review cycle is capped at three attempts.

**6. Parallel Safety Checks**

After reviewer approval or reaching the attempt limit, three independent graph branches evaluate:

- Toxicity and tone.
- Copyright and originality risk.
- Cultural sensitivity.

A custom dictionary reducer combines the results into the shared graph state. The graph uses a fan-out/fan-in structure to wait for all three checks before continuing.

**7. Human Review**

LangGraph's `interrupt()` pauses execution and presents the draft, reviewer feedback, and safety scores for human review.

The user can:

- Approve and finalize the draft.
- Provide revision instructions and resume the workflow.

## LangGraph Workflow

```text
                  START
                    |
                    v
                  Writer
                    |
              Tool Calls?
               /       \
             Yes        No
              |          |
              v          v
           Tavily     Extract Draft
              |          |
              +--> Writer
                         |
                         v
                      Reviewer
                         |
                  Approved or 3 Attempts?
                     /          \
                   No            Yes
                   |              |
                   v              v
                 Writer       Safety Checks
                                  |
                    +-------------+-------------+
                    |             |             |
                    v             v             v
                 Toxicity     Copyright      Culture
                    |             |             |
                    +-------------+-------------+
                                  |
                                  v
                            Human Review
                              /       \
                           Revise    Approve
                             |          |
                             v          v
                           Writer      END
```

## Human-in-the-Loop and Checkpointing

The workflow uses:

- `interrupt()` to pause execution and wait for a human decision.
- `MemorySaver` as the LangGraph checkpointer.
- A thread ID to identify an active workflow session.
- `Command(resume=...)` to continue execution with approval or revision feedback.

The current implementation uses in-memory checkpointing. Workflow state is not stored in a durable external database.

## FastAPI Endpoints

The project includes a FastAPI backend in `api.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API availability |
| POST | `/generate` | Generate a LinkedIn draft and run the workflow |
| POST | `/review` | Resume a paused workflow with approval or revision feedback |

### Example generation request

```json
{
  "topic": "Why human-in-the-loop matters in AI agents"
}
```

### Example review request

```json
{
  "thread_id": "your-workflow-thread-id",
  "decision": "Make the introduction shorter and add a practical example."
}
```

The API uses Pydantic models to validate request fields and structure its responses.

## Project Structure

```text
-Agentic-LinkedIn-Content-Studio/
│
├── .streamlit/
│
├── workflow.py
├── streamlit_app.py
├── api.py
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AnujMishra-coder/-Agentic-LinkedIn-Content-Studio.git
cd -Agentic-LinkedIn-Content-Studio
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Obtain API credentials from:

- Google AI Studio: https://aistudio.google.com/
- Groq: https://console.groq.com/
- Tavily: https://tavily.com/

Do not commit API keys or your `.env` file.

### 5. Run the Streamlit application

```bash
streamlit run streamlit_app.py
```

### 6. Run the FastAPI backend

Install Uvicorn if it is not already installed:

```bash
pip install uvicorn
```

Start the API:

```bash
uvicorn api:app --reload
```

Open the interactive API documentation at:

```text
http://127.0.0.1:8000/docs
```

## Important Implementation Notes

- The writer and reviewer are separate LLM roles within a LangGraph workflow.
- Tavily Search is called through tool calling when the writer requests research.
- Safety scores are model-generated risk indicators, not formal legal or compliance certifications.
- Human review remains part of the finalization process.
- `MemorySaver` stores checkpoints in memory; application restarts can lose active workflow state.
- The current API configuration allows cross-origin requests from all origins. Add authentication and restrict CORS origins before using the API in a production environment.
- The application generates drafts; it does not automatically publish posts to LinkedIn.

## Future Improvements

- Persistent checkpoint storage using a database-backed checkpointer.
- Authentication and authorization for API sessions.
- Configurable CORS and API rate limiting.
- More comprehensive content evaluation and safety testing.
- Additional research sources.
- Deployment monitoring and workflow observability.
- Improved evaluation of factual consistency and source attribution.

## Author

**Anuj Mishra**

- GitHub: https://github.com/AnujMishra-coder
- LinkedIn: https://linkedin.com/in/anujmishra2027
