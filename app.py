from utils.pdf_parser import extract_text_from_pdf
pdf_file = "resume_sample_student8ea47e04a8fe67e6b7acff0000376a3b.pdf"
text = extract_text_from_pdf(pdf_file)
print(text)