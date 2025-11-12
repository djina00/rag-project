import re
import fitz  # PyMuPDF
from unstructured.partition.pdf import partition_pdf


class PDFStructureExtractor:

    def __init__(self, pdf_path):
        """
        strategy: 'fast' (PyMuPDF) ili 'smart' (unstructured)
        """
        self.pdf_path = pdf_path
        self.structure = []

    # Za sada se ne koristi
    def extract_smart_structure(self):
        """AI-based struktura"""

        # Automatski detektuje naslove, pasuse, liste, tabele
        elements = partition_pdf(
            filename=self.pdf_path,
            strategy="auto",  # "fast", #"hi_res", "ocr_only"
            infer_table_structure=True,
            extract_images_in_pdf=False
        )
        print(f"TOTAL ELEMENTS: {len(elements)}")
        for element in elements:
            element_type = type(element).__name__

            if element_type == "Title":
                print(f"\n TITLE: {element.text}")

            elif element_type == "NarrativeText":
                print(f"PARAGRAPH: {element.text[:100]}...")

            elif element_type == "ListItem":
                print(f" LIST: {element.text}")

            elif element_type == "Table":
                print(f" TABLE: {element.metadata.text_as_html}")

            elif element_type == "Header":
                print(f"HEADER: {element.text}")

            elif element_type == "Footer":
                print(f" FOOTER: {element.text}")

    def _add_new_section(self, new_section_name, new_section_number, heading_level):
        current_section = {
            "heading": new_section_name,
            "number": new_section_number,
            "level": heading_level,
            "paragraphs": [],
            "subsections": [],
            "subsection_names": []
        }
        # Dodavanje novog sectiona
        self.structure.append(current_section)

        return current_section

    def _add_new_subsection(self, current_section, new_subsection_name):
        new_subsection = []
        current_section['subsection_names'].append(new_subsection_name)
        current_section['subsections'].append(new_subsection)

        return new_subsection

    def extract_hierarchical(self, end_text="", debug_print_level=0):
        """Ekstrakcija sa hijerarhijom (headings + content)"""
        doc = fitz.open(self.pdf_path)

        current_section = None
        new_section_number = None
        current_subsection = None
        subsection_number = None
        current_paragraph = None

        last_element = None
        last_line = None
        TITLE_ELEM = 1
        SECTION_ELEM = 2
        SUBSECTION_ELEM = 3
        NORMAL_TEXT_ELEM = 4
        SMALL_TEXT_ELEM = 5

        for page in doc:
            text_dict = page.get_text("dict")

            for block in text_dict["blocks"]:
                if "lines" not in block:
                    continue

                for line in block["lines"]:
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    font_size = max(span["size"] for span in line["spans"])
                    char_flags = line["spans"][0]["char_flags"]
                    heading_level = self._get_heading_level(font_size)

                    if debug_print_level >= 2:
                        print(f"TEXT = {text}")
                        print(f"MAX_SIZE = {font_size}")
                        # print(f"LINE = \n{line}")

                    # Radi testiranja, moze se dostaviti text kod koga se prekida parsiranje!
                    if text.startswith(end_text):
                        return self.structure

                    if not text:
                        continue

                    if heading_level == 0 or heading_level == 1:
                        # SECTION EXTRACTION

                        if debug_print_level >= 2:
                            print(f"LINE = \n{line}")

                        # Ako se naziv poglavlja-sekcije proteze na dva reda u istom fontu, onda samo prosirujemo prethodni naziv Section-a
                        if last_element == SECTION_ELEM:
                            current_section['heading'] += " " + text
                            if debug_print_level >= 1:
                                print(f"NOVI SECTION NAME: {current_section['heading']}")
                            continue

                        if heading_level == 0:
                            if text.isdigit():
                                new_section_number = int(text)
                                continue
                            else:
                                new_section_name = text

                        if heading_level == 1 and char_flags == 24:
                            if new_section_number is None:
                                new_section_name = text
                                new_section_number = 0
                            else:
                                new_section_name = str(new_section_number) + " " + text

                        current_section = self._add_new_section(new_section_name, new_section_number, heading_level)

                        current_subsection = None
                        current_paragraph = None

                        last_element = SECTION_ELEM
                        last_line = line

                        if debug_print_level >= 1:
                            print(f"NEW SECTION = {new_section_name}")


                    elif char_flags == 24:
                        # SUBSECTION EXTRACTION

                        if debug_print_level >= 2:
                            print(f"LINE = \n{line}")

                        if heading_level == 2 or heading_level == 3:
                            def is_hier_number(text):
                                return bool(re.fullmatch(r"\d+(\.\d+)+", text))

                            if is_hier_number(
                                    text):  # .isdigit(): #(not last_bbox or last_bbox[1] != line['bbox'][1]) and :
                                subsection_number = text
                                continue

                            # Ako se naziv potpoglavlja proteze na dva reda u istom fontu, onda samo prosirujemo prethodni naziv Subsection-a
                            if last_element == SUBSECTION_ELEM and font_size == max(
                                    span["size"] for span in last_line["spans"]):
                                current_section['subsection_names'][-1] += " " + text
                                if debug_print_level >= 1:
                                    print(f"NOVI SUBSECTION NAME: {current_section['subsection_names'][-1]}")
                                continue

                            if subsection_number:
                                new_subsection_name = str(subsection_number) + " " + text
                            else:
                                new_subsection_name = text

                            current_subsection = self._add_new_subsection(current_section, new_subsection_name)

                            subsection_number = None
                            current_paragraph = None

                            last_element = SUBSECTION_ELEM
                            last_line = line

                            if debug_print_level >= 1:
                                print(f"NEW SUBSECTION = {new_subsection_name}")

                    elif heading_level == 3:  # Normal font_size, tj. font_size>10:
                        # Ekstrakcija obicnog teksta

                        if text.isdigit():
                            page_number = int(text)
                            if debug_print_level >= 1:
                                print(f"NEW PAGE NUMBER = {page_number}")
                            continue

                        # if not current_paragraph:
                        #     if not current_section:
                        #         print(f"ERROR: NEMA CURRENT SECTION-a: TEXT = {text}")
                        #         exit()
                        if not current_paragraph:
                            if not current_section:
                                if debug_print_level >= 1:
                                    print(f"WARNING: No current section, creating default for text: {text[:50]}")
                                # Kreira se default section i subsections
                                current_section = self._add_new_section("Default Section", 0, heading_level=3)
                                current_subsection = self._add_new_subsection(current_section, "Default Subsection")

                            # Odmah posle pocetka poglavlja-sectiona, krece tekst bez formiranja subsectiona, pa kreiramo neimonovani subsection
                            if current_subsection is None:
                                current_subsection = self._add_new_subsection(current_section, "")

                                if debug_print_level >= 1:
                                    print(f"PAZNJA:  NEW DEFAULT SUBSECTION:")

                            current_paragraph = ""
                            current_paragraph_box = line['bbox']  # Pamtimo poziciju prvog reda u pasusu gde se nalazi

                        if debug_print_level >= 2:
                            print(f"LINE = \n{line}")

                        if text.endswith("-"):
                            current_paragraph += text[:-1]  # uklonimo crticu i ne dodajemo razmak
                        else:
                            current_paragraph += text + " "

                        if line['bbox'][2] > current_paragraph_box[
                            2]:  # Ako se desi neka anomalija, da tekst u kasnijima redovima ide do kraja margine
                            current_paragraph_box = list(current_paragraph_box)
                            current_paragraph_box[2] = line['bbox'][2]

                            # Detekcija ako poslednji red ne ide do kraja margine, to znaci da je kraj pasusa
                        if current_paragraph_box[2] - line['bbox'][2] > 5 and not (
                                line['bbox'][0] - current_paragraph_box[0] > 5):
                            if debug_print_level >= 1:
                                print(f"NOVI PARAGRAF:\n{current_paragraph}")

                            current_subsection.append(current_paragraph)
                            current_paragraph = None

                        last_element = NORMAL_TEXT_ELEM

                    elif font_size < 10:
                        # Header ili Footer text
                        last_element = SMALL_TEXT_ELEM

                        if debug_print_level >= 2:
                            print(f"LINE = \n{line}")

                        continue

        return self.structure

    def _get_heading_level(self, font_size):
        """Odredjivanje nivoa naslova po veličini fonta - NIJE UNIVERZALNO """
        if font_size > 15.50:
            return 0
        elif font_size > 14.90:
            return 1
        elif font_size > 11.90:
            return 2
        elif font_size > 10.90:
            return 3
        else:
            return 4

    def get_paragraph_list(self, num_paragraphs=10):
        paragraph_list = []

        for section in self.structure:
            for i, subsection in enumerate(section['subsections']):
                for paragraph in subsection:
                    paragraph_list.append(paragraph)

                    if len(paragraph_list) >= num_paragraphs:
                        return paragraph_list

        return paragraph_list

    def get_paragraph_with_subsection_ids(self, num_paragraphs=10):
        """
        Vraca listu paragrafa sa njihovim ID-jevima i parent (subsection) ID-jevima.

        Returns:
            tuple: (paragraph_list, paragraph_ids, subsection_ids)
        """
        paragraph_list = []
        paragraph_ids = []
        subsection_ids = []

        paragraph_counter = 0

        for section_idx, section in enumerate(self.structure):
            section_name = section.get('heading', f"section_{section_idx}")

            for subsection_idx, subsection in enumerate(section['subsections']):
                subsection_name = section['subsection_names'][subsection_idx] if subsection_idx < len(section['subsection_names']) else f"subsection_{subsection_idx}"
                subsection_id = f"{section_name}_{subsection_name}"

                for paragraph in subsection:
                    paragraph_list.append(paragraph)
                    paragraph_ids.append(f"para_{paragraph_counter}")
                    subsection_ids.append(subsection_id)
                    paragraph_counter += 1

                    if len(paragraph_list) >= num_paragraphs:
                        return paragraph_list, paragraph_ids, subsection_ids

        return paragraph_list, paragraph_ids, subsection_ids


# ==================== KORIŠĆENJE ====================

if __name__ == "__main__":

    pdf_extractor = PDFStructureExtractor("data/kosovska_legenda.pdf")

    # end_text = text pri kojem se prekida parsiranje, radi debuga
    # debug_print_level: 0 - no print (ERRORS), 1 - INFO LEVEL, 2 - DEBUG LEVEL
    doc_structure = pdf_extractor.extract_hierarchical(end_text='NO_PATTERN_END_TEXT', debug_print_level=0)

    for section in doc_structure:
        print(f"\n{'#' * (4 - section['level'])} Section: {section['heading']}")
        for i, subsection in enumerate(section['subsections']):
            print(f"-> Subsection: {section['subsection_names'][i]}")
            for paragraph in subsection:
                print(f"---> Paragraph: {paragraph[:50]}")
