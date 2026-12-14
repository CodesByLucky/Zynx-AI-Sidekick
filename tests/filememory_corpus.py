"""A synthetic personal document collection for judging file-memory search quality (no tests in here). 

About 40 documents a student in India might keep in Documents and Downloads, all invented (fake names, numbers and
organisations), and ~25 queries in three classes:

* ``name``     the words are in the file name (what P0 already does);
* ``keyword``  the words are in the text but not the name (what P1's BM25 adds);
* ``meaning``  NO word of the query occurs in the file's name or text ("the doc about my internship" for
               ``Offer_letter_Acme.pdf``): only a model that knows what words mean can find it. ``shared_words`` checks it.

``build(tree)`` writes the files under the ``FMTree`` of ``filememory_common``. ``evaluate(fm, queries)`` returns hit rates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from filememory import names

# ------------------------------------------------------------------ the documents


@dataclass
class Doc:
    where: str                       # "docs" or "dl" (Documents or Downloads) + "/" + relative path
    body: list = field(default_factory=list)           # paragraphs (pdf, docx, txt, md) or rows (xlsx)

    @property
    def name(self) -> str:
        return self.where.rsplit("/", 1)[-1]


DOCS: list[Doc] = [
    Doc("docs/Career/Offer_letter_Acme.pdf", [
        "Acme Technologies Pvt Ltd, 4th Floor, Cyber Park, Gurugram. Date: 12 May 2025.",
        "Dear Rahul Sharma, we are delighted to offer you a three month placement as a Software Engineering Trainee in our "
        "platform team, starting 2 June 2025 and ending 29 August 2025. You will receive a monthly stipend of Rs 25,000 "
        "and will work under the guidance of a mentor from the backend group.",
        "Please sign and return the duplicate copy of this letter by 20 May 2025 to confirm your acceptance. "
        "We look forward to welcoming you to the team. Regards, Neha Kapoor, Talent Acquisition."]),
    Doc("docs/Career/Rahul_Sharma_CV.pdf", [
        "Rahul Sharma. Security operations analyst. rahul.sharma@example.com. Delhi.",
        "Summary: final year B.Tech student with hands-on experience in a security operations centre. Monitored alerts in "
        "Splunk and Microsoft Sentinel, triaged phishing reports, wrote detection rules and ran threat hunting exercises. "
        "Certified Ethical Hacker (CEH). Practised penetration testing on Hack The Box and TryHackMe, top 5 percent.",
        "Skills: SIEM, incident response, malware analysis, Wireshark, Nmap, Burp Suite, Python, Linux, MITRE ATT&CK, "
        "vulnerability assessment, network security, firewalls, log analysis."]),
    Doc("docs/Career/Rahul_Sharma_CV_web.pdf", [
        "Rahul Sharma. Frontend and full stack developer. rahul.sharma@example.com. Delhi.",
        "Summary: builds responsive websites and single page applications. Projects: an e-commerce storefront in React with "
        "a Node and Express backend and MongoDB, a portfolio site, a weather dashboard that calls a public REST API.",
        "Skills: JavaScript, TypeScript, React, Redux, HTML, CSS, Tailwind, Node.js, Git, Figma, responsive design, "
        "accessibility, unit testing with Jest."]),
    Doc("docs/College/Marksheet_Sem6.pdf", [
        "Delhi Technical University. Statement of marks, Bachelor of Technology, Semester VI examination, May 2025.",
        "Roll number 21/CSE/114. Name: Rahul Sharma. Computer Networks 86 out of 100, Compiler Design 79, Machine Learning 91, "
        "Information Security 88, Software Engineering 82, Elective Cloud Computing 90.",
        "SGPA 8.7. CGPA up to semester VI: 8.42. Result: passed with distinction."]),
    Doc("docs/College/Degree_Provisional_Certificate.pdf", [
        "Delhi Technical University. This is to certify that Rahul Sharma has fulfilled the requirements for the award of "
        "the degree of Bachelor of Technology in Computer Science and Engineering. Convocation to be notified."]),
    Doc("docs/College/Sem6_Schedule.xlsx", [
        ["Day", "9:00-10:00", "10:00-11:00", "11:15-12:15", "2:00-4:00"],
        ["Monday", "Compiler Design lecture", "Computer Networks lecture", "Machine Learning lecture", "Networks lab Room 204"],
        ["Tuesday", "Machine Learning lecture", "Software Engineering", "Information Security lecture", "Project work"],
        ["Wednesday", "Cloud Computing", "Compiler Design tutorial", "Free", "Security lab Room 310"],
        ["Thursday", "Information Security", "Computer Networks tutorial", "Software Engineering", "Seminar"],
        ["Friday", "Cloud Computing", "Machine Learning lab", "Machine Learning lab", "Mentoring hour"]]),
    Doc("docs/College/CS302_Syllabus.pdf", [
        "CS302 Operating Systems. Course outline. Unit 1: introduction, system calls, processes and threads. Unit 2: CPU "
        "scheduling, synchronisation, semaphores and monitors. Unit 3: deadlocks, memory management, paging and "
        "segmentation, virtual memory. Unit 4: file systems and disk scheduling. Recommended text: Silberschatz, Galvin."]),
    Doc("docs/College/Notes_OS_Unit3.md", [
        "# Operating systems unit 3",
        "A deadlock needs four conditions at once: mutual exclusion, hold and wait, no preemption and circular wait. "
        "The banker's algorithm checks whether granting a request leaves the system in a safe state. Paging splits memory "
        "into fixed frames; a page table maps virtual pages to frames and the TLB caches recent translations."]),
    Doc("docs/College/Final_Year_Project_Report.docx", [
        "Network Intrusion Detection using Machine Learning",
        "Abstract. We build a detector for malicious traffic on a campus network. Packets are captured with Wireshark, "
        "flows are summarised into features and a random forest separates normal behaviour from port scans, brute force "
        "logins and denial of service floods. On the CIC-IDS2017 benchmark the model reaches 98.7 percent accuracy with a "
        "false alarm rate of 0.4 percent. We discuss deployment next to a Snort sensor and the limits of signature rules."]),
    Doc("docs/College/2403.01234v2.pdf", [
        "Efficient Fine-Tuning of Large Language Models with Low-Rank Adapters. Abstract.",
        "We study how to adapt pretrained transformers to new tasks while training under one percent of the parameters. "
        "Low-rank updates to the attention matrices recover most of the accuracy of full fine-tuning on classification, "
        "summarisation and question answering benchmarks, cutting GPU memory by a factor of three. We release code and "
        "checkpoints."]),
    Doc("docs/College/LOR_Prof_Mehta.pdf", [
        "To whom it may concern. I have known Rahul Sharma for two years as his professor in the Department of Computer "
        "Science. He is among the most diligent students I have taught, led his team to a national hackathon final and "
        "I recommend him without reservation for postgraduate study or industry roles. Prof. A. Mehta."]),
    Doc("docs/College/Scholarship_Application.docx", [
        "Merit scholarship application form, academic year 2025-26.",
        "Applicant: Rahul Sharma. Family annual income: Rs 4,80,000. I request financial support for the final year tuition. "
        "Enclosures: income certificate, previous semester marks, bank passbook copy, photograph."]),
    Doc("docs/Home/Electricity_Bill_Mar2025.pdf", [
        "Delhi Discom. Consumer number 1520 6678 41. Billing period 01 Feb 2025 to 28 Feb 2025.",
        "Units consumed: 312 kWh. Fixed charges Rs 360. Energy charges Rs 1,744. Surcharge Rs 84. Total amount payable "
        "Rs 2,188 by 15 March 2025. Previous reading 11204, present reading 11516."]),
    Doc("docs/Home/Saket_Lease_2025.pdf", [
        "Residential lease deed made on 1 July 2025 between Mr. Anil Verma (Landlord) and Mr. Rahul Sharma (Tenant) for the "
        "two bedroom apartment at B-12, Saket, New Delhi.",
        "The Tenant shall remit a monthly rental of Rs 18,000 on or before the fifth of every month and a refundable "
        "security deposit of Rs 36,000. The term is eleven months; either side may end it with a notice of one month."]),
    Doc("docs/Home/Aadhaar_Letter.pdf", [
        "Unique Identification Authority of India. Enrolment number 1234/56789/01234 (sample).",
        "Aadhaar number: XXXX XXXX 4821. Name: Rahul Sharma. Date of birth: 14/08/2003. Address: B-12, Saket, New Delhi 110017. "
        "This letter is a proof of identity and address. Mobile linked: XXXXXX7391."]),
    Doc("docs/Home/Passport_Application_Ack.pdf", [
        "Passport Seva. Application acknowledgement. File number DL1075123456725. Applicant: Rahul Sharma. Type of "
        "application: fresh booklet, 36 pages. Appointment at Regional Passport Office, Bhikaji Cama Place, 9 Sep 2025, "
        "10:30 am. Carry original documents."]),
    Doc("docs/Home/Star_Health_Policy.pdf", [
        "Star Health and Allied Insurance. Family floater policy number P/121100/01/2025/004417. Sum insured Rs 5,00,000. "
        "Covers hospitalisation, day care procedures, ambulance and pre and post admission costs. Premium Rs 14,820 per year. "
        "Waiting period of thirty days for illnesses; two years for pre-existing conditions."]),
    Doc("docs/Home/Bike_Insurance_Renewal.pdf", [
        "Two wheeler package policy. Vehicle: Honda Activa 6G, registration DL 8S AB 4471. Insured declared value Rs 61,200. "
        "Own damage and third party liability cover. No claim bonus 25 percent. Valid from 3 Aug 2025 to 2 Aug 2026."]),
    Doc("docs/Health/Apollo_Discharge.pdf", [
        "Apollo Hospitals. Discharge summary. Patient: Rahul Sharma, 22 years. Admitted: 4 January 2025. Discharged: "
        "7 January 2025.",
        "Diagnosis: acute appendicitis. Procedure: laparoscopic appendicectomy under general anaesthesia, uneventful. "
        "Advice: rest for two weeks, avoid lifting, antibiotics for five days, review in the outpatient clinic after ten days."]),
    Doc("docs/Money/SBI_Statement_Q3.pdf", [
        "State Bank of India. Statement of account, savings 3318 0042 977. Period 1 Jul 2025 to 30 Sep 2025.",
        "01 Jul Opening balance 18,402. 03 Jul UPI debit Zomato 412. 05 Jul NEFT credit stipend Acme 25,000. 12 Jul ATM "
        "withdrawal 5,000. 01 Aug House rent transfer 18,000. 15 Aug UPI debit Amazon 1,899. 30 Sep Closing balance 21,744."]),
    Doc("docs/Money/Payslip_Oct2025.pdf", [
        "Acme Technologies Pvt Ltd. Salary slip for October 2025. Employee: Rahul Sharma. Designation: Associate Engineer.",
        "Basic Rs 40,000. House rent allowance Rs 16,000. Special allowance Rs 14,000. Gross Rs 70,000. Provident fund "
        "Rs 4,800. Professional tax Rs 200. Income tax deducted Rs 3,500. Net pay Rs 61,500."]),
    Doc("docs/Money/ITR_AY2526_Ack.pdf", [
        "Income Tax Department. Acknowledgement of electronically filed return, assessment year 2025-26, form ITR-1. "
        "Total income Rs 3,05,000. Tax payable nil. Refund Rs 2,140 credited. Filed on 28 July 2025. Verified using Aadhaar OTP."]),
    Doc("docs/Money/Monthly_Budget_2025.xlsx", [
        ["Category", "Planned", "Actual"], ["Rent", 18000, 18000], ["Groceries", 6000, 6850], ["Transport", 2500, 2210],
        ["Eating out", 3000, 4120], ["Subscriptions", 800, 800], ["Savings", 15000, 12000]]),
    Doc("docs/Travel/Goa_Trip_Plan.docx", [
        "Goa trip, 20 to 24 December. Day 1: arrive at Dabolim, check in near Baga beach, evening at the shacks. "
        "Day 2: Old Goa churches and Fontainhas. Day 3: scooter ride to Palolem, kayaking. Day 4: spice plantation, "
        "flea market at Anjuna. Book the beach huts early; carry sunscreen."]),
    Doc("docs/Travel/Indigo_Boarding_6E2041.pdf", [
        "IndiGo boarding pass. Flight 6E 2041, Delhi (DEL) to Bengaluru (BLR), 18 October 2025, departure 06:25, gate 14, "
        "seat 17C. Passenger: SHARMA/RAHUL MR. Baggage 15 kg check-in, 7 kg cabin."]),
    Doc("docs/Notes/Grandma_Dal_Makhani.txt", [
        "Soak one cup of whole black lentils and a handful of kidney beans overnight. Pressure cook with salt until very "
        "soft. Fry onion, ginger and garlic in butter, add tomato puree and chilli, then the lentils. Simmer for an hour, "
        "finish with cream and a spoon of kasuri methi. Better the next day."]),
    Doc("docs/Notes/Standup_Notes_Nov.md", [
        "# Team standup, 4 November",
        "Backend: migrated the orders service to the new queue, latency down 30 percent. Blockers: staging database is "
        "slow. Frontend: checkout page redesign in review. Action items: Priya to profile the slow queries, "
        "Rahul to write the rollout plan by Friday."]),
    Doc("docs/Notes/python_cheatsheet.md", [
        "# Python cheat sheet",
        "List comprehension: [x*x for x in range(10)]. Dictionaries: d.get(key, default). f-strings: f'{name}!r'. "
        "Virtual environments: python -m venv .venv. Decorators wrap a function. Context managers use with. "
        "pathlib.Path('a') / 'b' joins paths."]),
    Doc("docs/Notes/Docker_Setup_Notes.txt", [
        "Install Docker Desktop, enable WSL 2. docker build -t app . then docker run -p 8080:80 app. docker compose up -d "
        "starts the stack. Remove dangling images with docker image prune. Volumes keep the database between restarts."]),
    Doc("docs/Notes/Journal_Oct.txt", [
        "Slow week. Felt anxious before the viva but it went well. Started running again, two kilometres, the knees "
        "complain. Want to call mom on Sunday. Need to be less on the phone at night and sleep before midnight."]),
    Doc("dl/Airtel_Postpaid_Sep.pdf", [
        "Airtel. Postpaid bill for September 2025. Mobile number 98xxxxxx21. Plan Rs 599: 75 GB data, unlimited calls, "
        "100 SMS per day. Bill amount Rs 706 including GST. Due date 12 October 2025. Pay through the app or UPI."]),
    Doc("dl/HP_Laptop_Invoice.pdf", [
        "Tax invoice. Sold by Vijay Sales, Nehru Place. Invoice number VS/25/10934, date 9 August 2025.",
        "HP Pavilion 15 laptop, Core i5 13th generation, 16 GB RAM, 512 GB SSD, serial 5CD3341XYZ. Amount Rs 62,990 including "
        "GST. One year onsite warranty; extended care pack not purchased. Payment: credit card."]),
    Doc("dl/Certificate_Google_Cybersecurity.pdf", [
        "Certificate of completion. Rahul Sharma has completed the Google Cybersecurity Professional Certificate, a course "
        "covering security domains, networks, Linux and SQL, assets and threats, detection and response, and Python "
        "automation. Issued 3 March 2025. Credential id GCS-77410."]),
    Doc("dl/SIH_Participation.pdf", [
        "Smart India Hackathon 2024. Certificate of participation awarded to Team Byte Rangers for the grand finale held at "
        "IIT Delhi. Problem statement: a low cost air quality sensor network for schools. Team members: Rahul Sharma, "
        "Priya Nair, Aman Gupta, Ishita Rao."]),
    Doc("dl/Concert_Ticket.pdf", [
        "Arijit Singh live in concert. Jawaharlal Nehru Stadium, 14 December 2025, gates open 5 pm. Block C, row 12, seat 8. "
        "Entry ticket, valid for one person. Nonrefundable. Please carry a photo ID."]),
    Doc("dl/TP-Link_Router_Manual.pdf", [
        "TP-Link AX1800 wireless router. Quick installation guide. Connect the modem to the WAN port, power on and wait "
        "for the light to turn solid. Open the setup page, create a network name and a strong password. For a factory reset "
        "hold the reset button for ten seconds."]),
    Doc("dl/Gym_Membership_Receipt.pdf", [
        "Cult Fit, Saket centre. Receipt for a six month membership starting 1 Sept 2025. Amount Rs 7,200 paid by UPI. "
        "Includes group classes, strength floor and steam room. Freeze allowed for fifteen days."]),
    Doc("dl/Cover_Letter_Infosys.docx", [
        "Dear Hiring Manager, I am applying for the Systems Engineer trainee role. During my months at Acme I built a "
        "service that reduced report generation from ten minutes to forty seconds, and I enjoy debugging production "
        "problems. I would welcome the chance to discuss how I can contribute. Sincerely, Rahul Sharma."]),
]


# ------------------------------------------------------------------ the queries

@dataclass
class Q:
    text: str
    gold: tuple                 # file names, any of which is a correct answer
    klass: str                  # name | keyword | meaning


QUERIES: list[Q] = [
    # --- name: words in the file name
    Q("offer letter", ("Offer_letter_Acme.pdf",), "name"),
    Q("marksheet", ("Marksheet_Sem6.pdf",), "name"),
    Q("laptop invoice", ("HP_Laptop_Invoice.pdf",), "name"),
    Q("send me my web cv", ("Rahul_Sharma_CV_web.pdf",), "name"),
    Q("docker notes", ("Docker_Setup_Notes.txt",), "name"),
    Q("budget spreadsheet", ("Monthly_Budget_2025.xlsx",), "name"),
    # --- keyword: words in the text, not in the name
    Q("splunk sentinel", ("Rahul_Sharma_CV.pdf",), "keyword"),
    Q("react node mongodb", ("Rahul_Sharma_CV_web.pdf",), "keyword"),
    Q("appendicectomy", ("Apollo_Discharge.pdf",), "keyword"),
    Q("CIC-IDS2017 random forest", ("Final_Year_Project_Report.docx",), "keyword"),
    Q("security deposit eleven months", ("Saket_Lease_2025.pdf",), "keyword"),
    Q("kasuri methi", ("Grandma_Dal_Makhani.txt",), "keyword"),
    Q("seat 17C Bengaluru", ("Indigo_Boarding_6E2041.pdf",), "keyword"),
    # --- meaning: no word of the query occurs in the file's name or text
    Q("the doc about my internship", ("Offer_letter_Acme.pdf",), "meaning"),
    Q("paper showing my grades", ("Marksheet_Sem6.pdf",), "meaning"),
    Q("papers about hacking jobs", ("Rahul_Sharma_CV.pdf", "Certificate_Google_Cybersecurity.pdf"), "meaning"),
    Q("what I pay for the flat", ("Saket_Lease_2025.pdf",), "meaning"),
    Q("how much power did we use", ("Electricity_Bill_Mar2025.pdf",), "meaning"),
    Q("when are my classes", ("Sem6_Schedule.xlsx",), "meaning"),
    Q("what happened when I was ill", ("Apollo_Discharge.pdf",), "meaning"),
    Q("the paper that confirms who I am", ("Aadhaar_Letter.pdf", "Passport_Application_Ack.pdf"), "meaning"),
    Q("my money in and out last quarter", ("SBI_Statement_Q3.pdf",), "meaning"),
    Q("that family recipe", ("Grandma_Dal_Makhani.txt",), "meaning"),
    Q("scientific article about artificial intelligence", ("2403.01234v2.pdf",), "meaning"),
    Q("protection for my scooter", ("Bike_Insurance_Renewal.pdf",), "meaning"),
    Q("ideas for our vacation by the sea", ("Goa_Trip_Plan.docx",), "meaning"),
]


# Written after the fusion weights were tuned on QUERIES and never used to tune anything: an honest check that the
# settings are not just fitted to the first 26 questions. All 'meaning' (no shared word with the gold file).
HELD_OUT: list[Q] = [
    Q("my cellular subscription charges", ("Airtel_Postpaid_Sep.pdf",), "meaning"),
    Q("evidence that I took part in a coding contest", ("SIH_Participation.pdf",), "meaning"),
    Q("admission to the singer's performance", ("Concert_Ticket.pdf",), "meaning"),
    Q("fix my internet box", ("TP-Link_Router_Manual.pdf",), "meaning"),
    Q("stuff to do at work this week", ("Standup_Notes_Nov.md",), "meaning"),
    Q("my workout club payment", ("Gym_Membership_Receipt.pdf",), "meaning"),
    Q("my personal diary", ("Journal_Oct.txt",), "meaning"),
    Q("the letter where a teacher vouches for me", ("LOR_Prof_Mehta.pdf",), "meaning"),
    Q("monthly earnings breakdown", ("Payslip_Oct2025.pdf",), "meaning"),
]


# ------------------------------------------------------------------ the V2 live-check situations (small, apart from DOCS)
# A live check of 49 synthetic files with the real model found: a course-notes PDF ahead of the CV for "cybersecurity
# resume", the wrong CV picked silently for "resume" when two exist, "word document" returning the password files,
# "in downloads" ignored, and a code folder that find_files could never return. These few files rebuild those
# situations; they are NOT part of DOCS / QUERIES (the quality report above is unchanged). ``build(tree, V2_DOCS)``.

V2_DOCS: list[Doc] = [
    Doc("docs/Jobs/Priya_Sharma_CV_Cybersecurity.pdf", [
        "Priya Sharma - Curriculum Vitae. Cybersecurity analyst with two years in a SOC analyst role.",
        "Skills: SIEM, threat hunting, incident response, penetration testing, Wireshark, Splunk.",
        "Experience: junior SOC analyst at Northwind Labs, triaged alerts and wrote detection rules.",
        "Education: B.Tech Computer Engineering, Pune University."]),
    Doc("docs/Jobs/CV_2023_WebDev.pdf", [
        "Priya Sharma - Curriculum Vitae. Frontend web developer, React and JavaScript.",
        "Skills: HTML, CSS, TypeScript, React, Node, responsive design. Built the website for a local bakery."]),
    Doc("dl/Cybersecurity_Basics_Course_Notes.pdf", [
        "Cybersecurity basics - course notes. Confidentiality, integrity and availability. Threat models. Phishing.",
        "Defence in depth and least privilege."]),
    Doc("docs/Jobs/Offer_Letter_Acme_Corp.docx", [
        "Acme Corp - offer of employment. We are pleased to offer you the position of Security Analyst, joining 4 January."]),
    Doc("dl/report_final.docx", ["Final report. Summary of findings for the networking lab assignment."]),
    Doc("dl/old_form.doc", ["legacy word document body"]),
    Doc("docs/Finance/my_passwords.txt", ["email: priya@example.com / hunter2hunter2"]),
    Doc("docs/passwords/Bank_logins.txt", ["Net banking user priya.sharma"]),
    Doc("dl/Invoice_Electricity_Oct.pdf", ["Electricity invoice. Billing period: October 2026. Amount due: INR 2,340."]),
    Doc("docs/Finance/Invoice_Laptop_Aug.pdf", ["Laptop invoice. Sold by Vijay Sales. Amount INR 62,990 including GST."]),
    Doc("docs/Notes/Meeting_notes_Q3.md", ["# Q3 planning meeting. Agreed to move the release to November."]),
    Doc("dl/setup_notes.txt", ["How I installed the printer driver: download, run installer, reboot."]),
    Doc("docs/Code/chatbot/pyproject.toml", ["[project]", "name = 'chatbot'"]),
    Doc("docs/Code/chatbot/README.md", ["# chatbot", "A small telegram assistant for windows."]),
    Doc("docs/Code/chatbot/main.py", ["print('hello')"]),
]

# (query, the file that must come first). Judged with a fake embedder in test_filememory_search.py and with the real model
# in test_filememory_semantic.py (skipped without it).
V2_QUERIES: list[Q] = [
    Q("cybersecurity resume", ("Priya_Sharma_CV_Cybersecurity.pdf",), "name"),
    Q("send me my cybersecurity resume", ("Priya_Sharma_CV_Cybersecurity.pdf",), "name"),
    Q("web developer cv", ("CV_2023_WebDev.pdf",), "name"),
    Q("invoice in downloads", ("Invoice_Electricity_Oct.pdf",), "name"),
    Q("invoice in documents", ("Invoice_Laptop_Aug.pdf",), "name"),
]


# ------------------------------------------------------------------ writing the files

def build(tree, docs: Iterable[Doc] = DOCS) -> list[Path]:
    """Write every document under the throw-away Documents / Downloads of ``tree`` (an ``FMTree``)."""
    from filememory_common import make_docx, make_pdf, make_xlsx, write

    out = []
    for d in docs:
        base, rel = d.where.split("/", 1)
        p = (tree.docs if base == "docs" else tree.dl) / rel
        ext = names.ext_of(p.name)
        if ext == "pdf":
            make_pdf(p, [[line for para in d.body for line in _wrap(para)]])
        elif ext == "docx":
            make_docx(p, d.body)
        elif ext == "xlsx":
            make_xlsx(p, d.body)
        else:
            write(p, "\n\n".join(d.body))
        out.append(p)
    return out


def _wrap(text: str, width: int = 95) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


# ------------------------------------------------------------------ judging

def _words(text: str) -> set[str]:
    return {t for t in names.tokenize(text) if len(t) > 1}


def shared_words(q: Q, docs: Iterable[Doc] = DOCS) -> set[str]:
    """Query words (stopwords and kind words excluded) that appear, or share a five-letter start, with a word in the gold
    files' names or text. Empty for a 'meaning' query by construction."""
    by_name = {d.name: d for d in docs}
    qw = set(names.parse(q.text).tokens)
    hit: set[str] = set()
    for g in q.gold:
        d = by_name[g]
        text = " ".join([d.name, *[" ".join(map(str, r)) if isinstance(r, list) else r for r in d.body]])
        dw = _words(text)
        for w in qw:
            if w in dw or (len(w) >= 5 and any(x[:5] == w[:5] for x in dw)):
                hit.add(w)
    return hit


def rank_names(res) -> list[str]:
    return [h.name for h in res.hits]


@dataclass
class Score:
    top1: int = 0
    top3: int = 0
    n: int = 0
    misses: list = field(default_factory=list)

    def line(self) -> str:
        return f"top1 {self.top1}/{self.n} ({100 * self.top1 / max(1, self.n):.0f}%), top3 {self.top3}/{self.n} ({100 * self.top3 / max(1, self.n):.0f}%)"


def evaluate(search: Callable[[str], object], queries: Iterable[Q] = QUERIES) -> dict[str, Score]:
    """``search(text)`` returns a SearchResult. Hit rates per class and overall ('all')."""
    out: dict[str, Score] = {"all": Score()}
    for q in queries:
        got = rank_names(search(q.text))
        s = out.setdefault(q.klass, Score())
        for sc in (s, out["all"]):
            sc.n += 1
            if got[:1] and got[0] in q.gold:
                sc.top1 += 1
            if any(g in q.gold for g in got[:3]):
                sc.top3 += 1
        if not (got[:1] and got[0] in q.gold):
            s.misses.append((q.text, got[:3]))
    return out


def format_scores(label: str, sc: dict[str, Score]) -> str:
    parts = [f"{label:<28}"]
    for k in ("name", "keyword", "meaning", "all"):
        if k in sc:
            parts.append(f"{k}: {sc[k].line()}")
    return " | ".join(parts)
