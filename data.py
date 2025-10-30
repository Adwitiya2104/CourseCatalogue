import pdfplumber
import json
from collections import defaultdict

def extract_and_organize_pdf_data(pdf_path):
    
    raw_extracted_tables = defaultdict(list)
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            
            for i, page in enumerate(pdf.pages):
                page_number = i + 1
                tables = page.extract_tables() 
                
                if tables:
                    print(f"--- Page {page_number}: Found {len(tables)} table(s) ---")
                    for j, table in enumerate(tables):
                        
                        print(f"\n[Page {page_number}, Table {j+1}] Raw Data Structure:")
                        for row in table:
                            print(row)
                        
                        raw_extracted_tables[page_number].append(table)
                else:
                    print(f"--- Page {page_number}: No tables found automatically. ---")
                    
        return raw_extracted_tables

    except FileNotFoundError:
        print(f"ERROR: PDF file not found at '{pdf_path}'. Please check the path and filename.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during PDF processing: {e}")
        return None


# PREREQUISITE_MAP = {
#     'BCHY101P': 'BCHY101L (Corequisite)',
#     'BCSE102P': 'BCSE102L (Corequisite)',
#     'BCSE202P': 'BCSE202L (Corequisite)',
#     'BCSE204P': 'BCSE204L (Corequisite)',
#     'BMAT101P': 'BMAT101L (Corequisite)',
#     'BPHY101P': 'BPHY101L (Corequisite)',
#     # Foundational course prerequisites (Inferred from standard curricula)
#     'BCSE202L': 'BCSE101E/BCSE102L (Prerequisite)',
#     'BCSE204L': 'BCSE202L (Prerequisite)',
#     'BMAT201L': 'BMAT102L (Prerequisite)',
#     'BMAT205L': 'BMAT101L (Prerequisite)',
#     'BCSE304L': 'BCSE204L (Prerequisite)', # Theory of Computation requires Design & Analysis of Algorithms
#     # Add more as needed after manual review
# }

# # 2. Semester Mapping: INFERRED based on the course code numbering (1xx = Sem I, 2xx = Sem II/III, etc.)
# SEMESTER_MAP = defaultdict(lambda: 'TBD', {
#     # Semester I
#     'BCHY101L': 'I', 'BCHY101P': 'I', 'BCSE101E': 'I', 'BEEE102L': 'I', 'BEEE102P': 'I', 
#     'BENG101L': 'I', 'BENG101P': 'I', 'BMAT101L': 'I', 'BMAT101P': 'I', 'BPHY101L': 'I', 
#     'BPHY101P': 'I', 'BSTS101P': 'I',
#     # Semester II
#     'BCSE102L': 'II', 'BCSE102P': 'II', 'BCSE103E': 'II', 'BMAT102L': 'II', 'BSTS102P': 'II',
#     'BENG102P': 'II', 'BFLE200L': 'II', 'BSTS201P': 'II', 'BSTS202P': 'II',
#     # Semester III
#     'BCSE202L': 'III', 'BCSE202P': 'III', 'BECE102L': 'III', 'BECE102P': 'III', 'BMAT201L': 'III', 
#     'BMAT202L': 'III', 'BMAT202P': 'III', 'BHSM200L': 'III', 'BMAT205L': 'III',
#     # Semester IV
#     'BCSE204L': 'IV', 'BCSE204P': 'IV', 'BCSE205L': 'IV', 'BCSE203E': 'IV',
#     # Semester V
#     'BCSE301L': 'V', 'BCSE301P': 'V', 'BCSE302L': 'V', 'BCSE302P': 'V', 'BCSE303L': 'V', 
#     'BCSE303P': 'V', 'BCSE304L': 'V', 'BCSE305L': 'V', 'BCSE306L': 'V', 'BCSE399J': 'V',
#     # Semester VI
#     'BCSE307L': 'VI', 'BCSE307P': 'VI', 'BCSE308L': 'VI', 'BCSE308P': 'VI', 'BCSE309L': 'VI', 
#     'BCSE309P': 'VI', 'BCSE497J': 'VI',
#     # Semester VII/VIII
#     'BCSE498J': 'VII/VIII', 'BCSE499J': 'VII/VIII',
# })

def get_category_from_headers(table):
    
    if not table or not table[0]:
        return "Unknown Category"
    
    header_str = " ".join([str(x) for x in table[0] if x]).upper()
    
    if "FOUNDATION CORE" in header_str:
        return "Foundation Core"
    if "DISCIPLINE-LINKED ENGINEERING SCIENCES" in header_str:
        return "Discipline-linked Engineering Sciences"
    if "DISCIPLINE CORE" in header_str:
        return "Discipline Core"
    if "DISCIPLINE ELECTIVE" in header_str:
        return "Discipline Elective"
    if "PROJECTS AND INTERNSHIP" in header_str:
        return "Projects and Internship"
    if "OPEN ELECTIVE" in header_str:
        return "Open Elective"
    if "BRIDGE COURSE" in header_str:
        return "Bridge Course"
    if "NON-GRADED CORE REQUIREMENT" in header_str:
        return "Non-graded Core Requirement"
    
    return "Unknown Category"

def process_table_to_json(table_data):
    """
    Takes a single pdfplumber extracted table (list of lists), maps columns,
    cleans data, and applies enrichment.
    """
    courses = []
    if not table_data or len(table_data) < 2:
        return courses
    
    category = get_category_from_headers(table_data)
    
    header_row_index = -1
    for idx, row in enumerate(table_data):
        row_str = " ".join([str(c) for c in row if c is not None])
        if "Course Code" in row_str and "Credits" in row_str:
            header_row_index = idx
            break
            
    if header_row_index == -1:
        header_row_index = 1
        
    CODE_IDX = 1
    TITLE_IDX = 2
    TYPE_IDX = 3
    CREDIT_IDX = -1 
    
    data_rows = table_data[header_row_index + 1:]
    
    for row in data_rows:
        clean_row = [c.strip() if isinstance(c, str) else c for c in row if c is not None and c != '']
        
        if len(clean_row) < 3 or not any('L' in str(c) or 'E' in str(c) for c in clean_row[1:3]):
            continue
            
        try:
            course_code = clean_row[CODE_IDX]
            course_title = clean_row[TITLE_IDX].replace('\n', ' ').strip()
            course_type = clean_row[TYPE_IDX].replace('\n', ' ').strip()
            credits = clean_row[CREDIT_IDX].split()[-1].strip()

            course_obj = {
                "Course Code": course_code,
                "Course Title": course_title,
                "Course Type": course_type,
                "Credits": credits,
                "Category": category,
            }
            
            courses.append(course_obj)
            
        except IndexError:
            continue
        except Exception:
            continue
            
    return courses

def generate_final_json(extracted_data_by_page):
    """
    Takes the dictionary of extracted tables (by page) and produces the final JSON.
    """
    final_data = defaultdict(list)
    
    for page_num, tables in extracted_data_by_page.items():
        for table in tables:
            courses = process_table_to_json(table)
            
            if courses:
                category = courses[0]['Category']
                final_data[category].extend(courses)
                
    return json.dumps(dict(final_data), indent=2)


pdf_file = "D:\\Documents\\Semester 7\\NLP\\Code\\Curriculum_Student_BTECH-BCE-2022_22BCE0415_2025-09-28_00-58-49.pdf"
extracted_data_by_page = extract_and_organize_pdf_data(pdf_file)

json_output = generate_final_json(extracted_data_by_page)

try:
    with open("data.json", "x", encoding="utf-8") as f:
        f.write(json_output)
except FileExistsError:
    print("file.txt already exists, exclusive creation aborted.")