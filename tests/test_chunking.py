from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import split_text_into_chunks


PDF_PATH = "data/uploads/test.pdf"


def main():
    # Step 1: Extract text
    text = extract_text_from_pdf(PDF_PATH)

    print(f"Characters extracted: {len(text)}")

    # Step 2: Split text into chunks
    chunks = split_text_into_chunks(
        text,
        chunk_size=500,
        chunk_overlap=50
    )

    print(f"Number of chunks: {len(chunks)}")

    print("\n" + "=" * 60)

    for index, chunk in enumerate(chunks[:5]):
        print(f"\nCHUNK {index + 1}")
        print("-" * 60)
        print(chunk)


if __name__ == "__main__":
    main()