from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpoint,ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader


#step 1 indexing (doc uploader)

loader = PyPDFLoader(
    r"D:\langchains\collage_notes_assistant\basic_computer_engineering_notes.pdf"
)

docs=loader.load()


# indexing

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks =splitter.split_documents(docs)

# indexing (embedding generation)

embedd=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# indexing (storing in vector store)

vector_store=FAISS.from_documents(chunks,embedd)

#step 2 Retriever

retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})

#step 3 augmentation

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    temperature=0.2,
    max_new_tokens=256
)
model = ChatHuggingFace(llm=llm)

prompt=PromptTemplate(

template = """
    You are a helpful AI assistant.
    Answer the question ONLY from the provided context.

    If the answer is not available in the context,
    reply with:
    "I don't know based on the provided PDF."

    Context:
    {context}

    Question:
    {question}

    Answer:
""",
input_variables = ['context', 'question']

)
while True:
    question=input("Enter a question on this topic : ")
    print()

    if question.lower()=='exit':
        print("Thank you for asking question !!")
        print("EXIT!!")
        break

    retrieved_docs=retriever.invoke(question)

    context_text="\n\n".join(doc.page_content for doc in retrieved_docs)
    final_prompt=prompt.invoke({'context': context_text,'question': question})


#step 4 (generation)

    answer=model.invoke(final_prompt)
    print(answer.content)
