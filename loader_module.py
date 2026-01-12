from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_documents(source_path: Path):
    if not source_path.exists():
        raise FileNotFoundError(f"Source path not found: {source_path}")
    
    # If it's a directory, load all files
    if source_path.is_dir():
        print(f"Loading documents from directory: {source_path}")
        docs = []
        
        # Load markdown files
        try:
            md_loader = DirectoryLoader(str(source_path), glob="**/*.md", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
            md_docs = md_loader.load()
            docs.extend(md_docs)
            print(f"Loaded {len(md_docs)} markdown documents")
        except Exception as e:
            print(f"No markdown files found or error loading: {e}")
        
        # Load PDF files individually to handle errors better
        pdf_count = 0
        for pdf_file in source_path.glob("**/*.pdf"):
            try:
                print(f"Loading PDF: {pdf_file.name}")
                loader = PyPDFLoader(str(pdf_file))
                pdf_docs = loader.load()
                docs.extend(pdf_docs)
                pdf_count += len(pdf_docs)
                print(f"  Successfully loaded {len(pdf_docs)} pages from {pdf_file.name}")
            except Exception as e:
                print(f"  Error loading {pdf_file.name}: {e}")
                # Try alternative PDF loading method
                try:
                    from langchain_community.document_loaders import UnstructuredPDFLoader
                    loader = UnstructuredPDFLoader(str(pdf_file))
                    pdf_docs = loader.load()
                    docs.extend(pdf_docs)
                    pdf_count += len(pdf_docs)
                    print(f"  Successfully loaded {len(pdf_docs)} pages using alternative method")
                except Exception as e2:
                    print(f"  Alternative method also failed: {e2}")
        
        print(f"Loaded {pdf_count} PDF document pages")
        
        # Load DOCX files
        try:
            docx_loader = DirectoryLoader(str(source_path), glob="**/*.docx", loader_cls=Docx2txtLoader)
            docx_docs = docx_loader.load()
            docs.extend(docx_docs)
            print(f"Loaded {len(docx_docs)} DOCX documents")
        except Exception as e:
            print(f"No DOCX files found or error loading: {e}")
        
        # Load text files
        try:
            txt_loader = DirectoryLoader(str(source_path), glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
            txt_docs = txt_loader.load()
            docs.extend(txt_docs)
            print(f"Loaded {len(txt_docs)} text documents")
        except Exception as e:
            print(f"No text files found or error loading: {e}")
        
        print(f"Total documents loaded: {len(docs)}")
        if len(docs) == 0:
            raise ValueError("No documents were loaded. Please check your dataset directory.")
        return docs
    else:
        # Single file loading
        if source_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(source_path))
        elif source_path.suffix.lower() == ".docx":
            loader = Docx2txtLoader(str(source_path))
        else:
            loader = TextLoader(str(source_path), encoding="utf-8")
        
        docs = loader.load()
        print(f"Loaded {len(docs)} documents from: {source_path}")
        return docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)
