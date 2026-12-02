def parse_uploaded(uploaded):
 name=uploaded.name.lower();data=uploaded.getvalue()
 if name.endswith('.txt'):return data.decode('utf-8',errors='ignore')
 if name.endswith('.pdf'):
  import fitz;doc=fitz.open(stream=data,filetype='pdf');return '\n'.join(p.get_text() for p in doc)
 if name.endswith('.docx'):
  from docx import Document;import io;return '\n'.join(p.text for p in Document(io.BytesIO(data)).paragraphs)
 raise ValueError('Unsupported file format')
