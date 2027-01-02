from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

from src.schemas import Priority, TaskList

from pydantic import BaseModel, Field
from dotenv import load_dotenv
from datetime import date
import json
from pathlib import Path

class SearchArgs(BaseModel):
    query: str = Field(description = "A concise search query describing the specific information to look up in the local documents.")

class ExtractAndSaveArgs(BaseModel):
    raw_notes: str = Field(description = "The raw text content (from documents or conversation) containing the action items or tasks to extract and save.")
    source_doc: str = Field(description = "The filename of the source document (e.g. 'weekly_meeting_notes.md'), or 'user_chat' if the user provided the task directly in chat.")

class ListArgs(BaseModel):
    priority: Priority | None  = Field(description = "Optional priority filter ('low', 'medium', or 'high'). Leave null to list all saved tasks.", default = None)

@tool(
    "search_documents", 
    description = "Search the local knowledge base (meeting notes, policies, onboarding guides) for relevant excerpts and their source filenames." \
    " Use this only when answering questions that require information from the documents, not for casual greetings.",
    args_schema = SearchArgs,
)
def search_documents(query: str) -> str:
    load_dotenv()

    embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")
    vector_store = Chroma(
        embedding_function = embeddings,
        persist_directory = "./data/chroma_db",
    )
    response = vector_store.similarity_search(query, k = 3) # Kết quả trả về sẽ là 1 list Document

    if not response:
        return "No relevant documents found."
    
    result = "Query results: \n"

    for doc in response:
        result = result + doc.page_content + "\nSource: " + doc.metadata.get("source", "unknown") + "\n\n"

    return result

@tool(
    "extract_and_save_tasks", 
    description = "Extract structured action items (title, priority, deadline, source) from raw notes or meeting content and append them to the saved task list in tasks.json." \
    " Pass the document filename as source_doc, or 'user_chat' if the user typed the task directly.",
    args_schema = ExtractAndSaveArgs,
)
def extract_and_save_tasks(raw_notes: str, source_doc: str) -> str:
    load_dotenv()

    model = init_chat_model(
        model = "openai/gpt-oss-120b",
        model_provider = "groq",
        temperature = 0.1,
    ).with_structured_output(TaskList)

    prompt = [
        SystemMessage("Extract all actionable tasks from the notes below and resolve relative dates using Today."),
        HumanMessage(f"- Today: {date.today().strftime('%A, %Y-%m-%d')} \n- Source: {source_doc} \n- Notes: {raw_notes}")
    ]

    response = model.invoke(prompt)
    if not isinstance(response, TaskList):
        return "Error: agent response is not available!"
    if response.tasks == []:
        return "There is no task to save."
    
    tasks_list = []
    for task in response.tasks:
        tasks_list.append(task.model_dump(mode = "json")) 

    file_path = Path("./data/tasks.json")
    file_path.parent.mkdir(parents = True, exist_ok = True)

    try:
        with open(file_path, "r", encoding = "utf-8") as f:
            tasks = json.load(f)
    except FileNotFoundError:
        tasks = []
    except json.JSONDecodeError:
        tasks = []

    tasks.extend(tasks_list)

    with open(file_path, "w", encoding = "utf-8") as f:
        json.dump(tasks, f, ensure_ascii = False, indent = 2)
    
    return f"Successfully save {len(response.tasks)} tasks."

@tool(
    "list_tasks", 
    description = "List saved tasks from tasks.json. Optionally filter by priority ('low', 'medium', or 'high'); leave empty to return all saved tasks.",
    args_schema = ListArgs,
)
def list_tasks(priority: Priority | None = None) -> str:
    file_path = Path("./data/tasks.json")

    try:
        with open(file_path, "r", encoding = "utf-8") as f:
            tasks = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return "Not found any tasks."

    if not tasks:
        return "Not found any tasks."

    if priority is None:
        return json.dumps(tasks, ensure_ascii = False, indent = 2)
    else:
        filtered_tasks = []
        for task in tasks:
            if task.get("priority") == priority:
                filtered_tasks.append(task)

    if filtered_tasks == []:
        return f"Not found any tasks with {priority} priority."
    
    return json.dumps(filtered_tasks, ensure_ascii = False, indent = 2)