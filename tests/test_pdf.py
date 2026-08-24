from app.services.pdf_service import extract_text_from_pdf


PDF_PATH = "data/uploads/test.pdf"


def main():
    text = extract_text_from_pdf(PDF_PATH)

    print("=" * 60)
    print("PDF TEXT EXTRACTION SUCCESSFUL")
    print("=" * 60)

    print(f"\nCharacters extracted: {len(text)}")

    print("\nFirst 2000 characters:")
    print(text[:2000])


if __name__ == "__main__":
    main()