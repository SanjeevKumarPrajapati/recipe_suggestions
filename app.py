import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from recipes import recipes
from langchain_core.output_parsers import StrOutputParser

GROQ_API_KEY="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"

# ---------- LOAD EMBEDDINGS ----------
embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    api_key=GROQ_API_KEY
)

# ---------- UI CONFIG ----------
st.set_page_config(
    page_title="🍳 Recipe Chatbot",
    page_icon="🍲",
    layout="centered"
)

st.title("🍳 Smart Recipe Chatbot")
st.markdown("### Enter ingredients and get a recipe instantly!")

#creating a vector store
vector_db=Chroma.from_texts(recipes,embedding)

#creating a retriever
retriever=vector_db.as_retriever(search_kwargs={"k":2})

# ---------- PROMPT ----------
prompt= PromptTemplate(
    template="""
    -You are a cooking assistant.
    -Answer only from the provided context.
    - If the context is insufficient, say "I couldn’t find this information regarding this recipe
        You may try asking something else related some other recipe.".
    -Based on the available recipes, suggest ONE clear recipe.
    -Context:
    {available_recipe}

    Question:
    {question}
    """,
    input_variables=["question","available_recipe"]
)

chain = (
        RunnableParallel({
            "available_recipe": retriever,
            "question": RunnablePassthrough()
        })
        | prompt
        | model
        | StrOutputParser()
    )

# ---------- CHAT UI ----------
user_input = st.text_input(
    "🥕 Enter ingredients (comma separated)",
    placeholder="egg, onion"
)


if st.button("🍽️ Get Recipe"):
    if user_input.strip():
        with st.spinner("Cooking something delicious..."):
            response = chain.invoke(user_input)

        st.success("👨‍🍳 Recipe Found!")
        st.markdown(f"**📝 Recipe:**\n\n{response}")
    else:
        st.warning("Please enter ingredients!")

# ---------- FOOTER ----------
st.markdown("---")
st.caption("Built with LangChain • Streamlit")