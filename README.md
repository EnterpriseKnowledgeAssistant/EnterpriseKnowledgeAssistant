# Enterprise Knowledge Assistant

## Overview

Enterprise Knowledge Assistant is a Retrieval-Augmented Generation (RAG) application that answers questions from uploaded PDF documents using ChromaDB, LangChain, Google Gemini, and Streamlit.

## Features

* Upload and index PDF documents
* Semantic search using ChromaDB
* Retrieval-Augmented Generation (RAG)
* Google Gemini 2.5 Flash integration
* Streamlit web interface

## Tech Stack

* Python
* Streamlit
* LangChain
* ChromaDB
* Sentence Transformers
* Google Gemini API

## Project Structure

```
vectorstore/
│── app.py
│── ingest.py
│── rag.py
│── config.py
│── utils.py
│── requirements.txt
│── .env.example
```

## Installation

```bash
pip install -r requirements.txt
```

## Create Vector Database

```bash
python ingest.py
```

## Run Application

```bash
streamlit run app.py
```

## Environment Variable

Create a `.env` file:

```
GEMINI_API_KEY=YOUR_API_KEY
```
