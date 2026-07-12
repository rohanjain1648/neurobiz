"""
Task 1 - Dataset Preparation.

Builds a labelled corpus of 40+ prompts, documents, and conversation transcripts
covering the inefficiency patterns the pipeline targets (verbosity, redundancy,
low-relevance context, long-tail conversations, already-efficient prompts).

The samples are authored inline (fully offline / reproducible). Each record is
normalized to a consistent JSON schema and labelled Efficient / Medium-Cost /
High-Cost from its tiktoken token count.

Usage:
    python scripts/build_dataset.py
Output:
    data/dataset.jsonl   (one JSON record per line)
    data/dataset_summary.json
"""
import json
import os

import _bootstrap  # noqa: F401  (sets sys.path)
from _bootstrap import ROOT

from token_optimizer.features import cost_label
from token_optimizer.tokenization import count_tokens

MODEL = "gpt-4o"

# --------------------------------------------------------------------------- #
# Inline corpus
# --------------------------------------------------------------------------- #
PROMPTS_EFFICIENT = [
    ("Translate 'good morning' into Spanish.", "translation"),
    ("List three prime numbers greater than 50.", "math"),
    ("Summarize the plot of Romeo and Juliet in two sentences.", "summarize"),
    ("Write a Python function that reverses a string.", "coding"),
    ("What is the boiling point of water at sea level in Celsius?", "qa"),
    ("Classify this review as positive or negative: 'The food was cold.'", "classification"),
    ("Convert 5 kilometers to miles.", "conversion"),
    ("Give me a synonym for 'happy'.", "lexical"),
    ("Extract the email address from: contact us at sales@acme.io today.", "extraction"),
    ("Name the capital city of Japan.", "qa"),
]

PROMPTS_VERBOSE = [
    ("I would like you to please kindly help me out here. Basically, at this point in "
     "time, I was wondering if you could possibly, if it's not too much trouble, write "
     "a short poem about the ocean. Thank you so very much in advance for your help.",
     "creative"),
    ("As an AI language model, I want you to act as an expert. Due to the fact that I "
     "have a large number of tasks, could you please kindly summarize the following "
     "text for me in order to save time. It is important to note that I really need it "
     "to be concise. The text is about renewable energy adoption trends.",
     "summarize"),
    ("Please note that I would really appreciate it if you could, at your earliest "
     "convenience, generate a list of ten creative startup ideas. Needless to say, "
     "they should be original. Just to be clear, I want them to be in the fintech space.",
     "ideation"),
    ("For what it's worth, I was wondering if you could possibly explain to me, in order "
     "to help me understand, how photosynthesis works. Basically I just need the "
     "essentials. Thank you kindly for taking the time to do this for me.",
     "explain"),
    ("I would like you to please write an email. The email is to a client. The email "
     "should be professional. The email should thank them. The email should thank them "
     "for their business. The email should be polite and courteous and professional.",
     "writing"),
    ("Could you please kindly, if you don't mind, help me to make a decision about which "
     "programming language to learn first. Due to the fact that I am a beginner, and "
     "owing to the fact that I have limited time, I need something beginner friendly.",
     "advice"),
    ("Kindly note that it is important to note that the report, which is a report about "
     "sales, should contain sales figures, and the sales figures should be for the sales "
     "in the last quarter, which was the last quarter of the year.",
     "writing"),
    ("I really really want you to very carefully and very thoroughly review this code. "
     "It is very very important. The code is very long. Please be very very detailed in "
     "your review and make sure to be extremely thorough and comprehensive.",
     "coding"),
]

DOCUMENTS = [
    ("The quarterly business review is presented below for the leadership team. Revenue "
     "for the third quarter increased by twelve percent compared to the previous quarter. "
     "Revenue growth was driven primarily by an increase in new customer sign-ups. "
     "New customer sign-ups increased because of the successful marketing campaign. "
     "The marketing campaign was launched at the beginning of the quarter. "
     "Customer churn decreased by three percent during the same period. "
     "Customer churn decreased because of improvements to the onboarding experience. "
     "The product team shipped four new features during the quarter. "
     "The four new features were well received by customers according to survey data. "
     "Operating costs remained flat compared to the previous quarter. "
     "Operating costs remained flat despite the increase in revenue. "
     "In summary, the third quarter was a strong quarter for the business overall. "
     "In summary, revenue grew, churn fell, and new features shipped on schedule.",
     "business_report"),
    ("Introduction to Cloud Computing. Cloud computing is the delivery of computing "
     "services over the internet. These services include servers, storage, databases, "
     "networking, and software. Cloud computing offers faster innovation and flexible "
     "resources. There are three main types of cloud computing service models. The first "
     "model is Infrastructure as a Service, also known as IaaS. IaaS provides virtualized "
     "computing resources over the internet. The second model is Platform as a Service, "
     "also known as PaaS. PaaS provides a platform allowing customers to develop and run "
     "applications. The third model is Software as a Service, also known as SaaS. SaaS "
     "delivers software applications over the internet on a subscription basis. Cloud "
     "computing also has several deployment models including public, private, and hybrid "
     "clouds. Public clouds are owned and operated by third party providers. Private "
     "clouds are used exclusively by a single business or organization. Hybrid clouds "
     "combine public and private clouds bound together by technology.",
     "technical_doc"),
    ("Meeting notes from the weekly engineering sync. The team discussed the status of "
     "the migration project. The migration project is currently on track. The migration "
     "project is currently on track and expected to finish next month. Alice reported that "
     "the database migration is fifty percent complete. Bob reported that the API layer "
     "needs additional testing. The team agreed that additional testing is needed for the "
     "API layer. Carol raised a concern about the deployment timeline. The deployment "
     "timeline was discussed at length. The team decided to add a buffer to the deployment "
     "timeline. Action items were assigned to each team member. Alice will continue the "
     "database migration. Bob will write additional tests for the API layer. Carol will "
     "update the deployment timeline in the project tracker.",
     "meeting_notes"),
    ("Terms of Service Summary. By using this service you agree to the following terms. "
     "You must be at least eighteen years old to use this service. You are responsible for "
     "maintaining the confidentiality of your account. You are responsible for all "
     "activities that occur under your account. You agree not to use the service for any "
     "unlawful purpose. You agree not to attempt to gain unauthorized access to the "
     "service. We reserve the right to suspend or terminate your account at any time. We "
     "reserve the right to modify these terms at any time. Your continued use of the "
     "service constitutes acceptance of any modified terms. This service is provided on an "
     "as-is basis without warranties of any kind. We are not liable for any damages "
     "arising from your use of the service.",
     "legal_doc"),
    ("Product FAQ. Question: How do I reset my password? Answer: To reset your password, "
     "click the forgot password link on the login page and follow the instructions. "
     "Question: How do I reset my password if I do not receive the email? Answer: If you "
     "do not receive the password reset email, please check your spam folder and try "
     "again. Question: Can I change my email address? Answer: Yes, you can change your "
     "email address in the account settings page. Question: How do I cancel my "
     "subscription? Answer: You can cancel your subscription at any time from the billing "
     "section of your account settings. Question: Will I get a refund if I cancel? Answer: "
     "Refunds are provided on a pro-rated basis for annual plans only.",
     "faq"),
    ("Research abstract. Background: Sleep deprivation has been associated with impaired "
     "cognitive performance in numerous studies. Background: The mechanisms underlying "
     "this association remain incompletely understood. Methods: We conducted a randomized "
     "controlled trial with one hundred and twenty participants. Methods: Participants were "
     "randomly assigned to either a sleep-restricted group or a control group. Results: The "
     "sleep-restricted group showed a significant decline in reaction time. Results: The "
     "sleep-restricted group also showed reduced accuracy on memory tasks. Conclusion: "
     "These findings suggest that even short-term sleep restriction impairs cognition. "
     "Conclusion: Future research should investigate the long-term effects of sleep "
     "restriction on cognition.",
     "research_abstract"),
]

# a very long, highly redundant document to exercise summarization + chunking
_LONG = " ".join([
    "The customer support playbook defines how agents should handle common issues.",
    "Agents should always greet the customer politely and professionally.",
    "Agents should always greet the customer politely and with a professional tone.",
    "When a customer reports a billing issue, the agent should verify the account first.",
    "When a customer reports a billing issue, the agent must verify the account first.",
    "Verifying the account involves confirming the email and the last four digits of the card.",
    "For technical issues, the agent should ask for the error message and a screenshot.",
    "For technical issues, the agent should also ask for the browser and operating system.",
    "Escalations should be routed to the tier two team within fifteen minutes.",
    "Escalations should always be routed to the tier two team within fifteen minutes.",
    "The agent should document every interaction in the ticketing system.",
    "The agent should document every single interaction in the ticketing system thoroughly.",
    "Refund requests under fifty dollars can be approved by the agent directly.",
    "Refund requests over fifty dollars require manager approval before processing.",
    "At the end of every interaction the agent should thank the customer for their patience.",
    "At the end of every interaction the agent should thank the customer for their time.",
    "Customer satisfaction surveys are sent automatically after each resolved ticket.",
    "Customer satisfaction is the most important metric for the support organization.",
] * 3)
DOCUMENTS.append((_LONG, "support_playbook_long"))

CONVERSATIONS = [
    ([
        {"role": "system", "content": "You are a helpful and friendly customer support assistant. Always be polite, professional, and helpful to the customer at all times."},
        {"role": "user", "content": "Hi there, I was wondering if you could please kindly help me. I would really appreciate it. I forgot my password and I cannot log in."},
        {"role": "assistant", "content": "I'd be happy to help you reset your password. Please click the 'Forgot Password' link on the login page."},
        {"role": "user", "content": "Okay I clicked it but I did not get any email. What should I do now? I really need to log in."},
        {"role": "assistant", "content": "Please check your spam folder. If it's not there, I can trigger another reset email for you."},
        {"role": "user", "content": "I checked spam and it is not there either. Can you send it again please? My email is user@example.com."},
    ], "support_chat"),
    ([
        {"role": "system", "content": "You are a knowledgeable tutor."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "What is the capital of Germany?"},
        {"role": "assistant", "content": "The capital of Germany is Berlin."},
        {"role": "user", "content": "What is the capital of Italy?"},
        {"role": "assistant", "content": "The capital of Italy is Rome."},
        {"role": "user", "content": "And what is the capital of France again? I forgot."},
    ], "tutoring_chat"),
    ([
        {"role": "user", "content": "I would like you to please kindly help me plan a trip. I am thinking about going somewhere warm."},
        {"role": "assistant", "content": "Sure! Warm destinations include Spain, Thailand, and Mexico. What is your budget?"},
        {"role": "user", "content": "Basically my budget is around two thousand dollars. And I want to go for about one week or so."},
        {"role": "assistant", "content": "With a $2000 budget for a week, Mexico or Portugal are great value. Do you prefer beaches or cities?"},
        {"role": "user", "content": "I really really prefer beaches. Definitely beaches. I love the beach so much."},
    ], "planning_chat"),
    ([
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "How do I read a file in Python?"},
        {"role": "assistant", "content": "Use `with open('file.txt') as f: data = f.read()`."},
        {"role": "user", "content": "Thanks. How do I write to a file in Python?"},
        {"role": "assistant", "content": "Use `with open('file.txt', 'w') as f: f.write(text)`."},
    ], "coding_chat"),
    ([
        {"role": "user", "content": "Can you review my idea? I want to build an app. The app is for tracking habits. The app tracks habits daily. Users log habits. The app shows streaks."},
        {"role": "assistant", "content": "That's a solid idea. Habit trackers with streaks are proven. What makes yours different?"},
        {"role": "user", "content": "It is different because it uses AI. The AI gives advice. The AI gives advice based on habits. It is AI powered advice for habits."},
    ], "product_chat"),
    ([
        {"role": "system", "content": "You are an assistant. You are helpful. You are concise. You are accurate. You are friendly. You always help users."},
        {"role": "user", "content": "What time zone is New York in?"},
        {"role": "assistant", "content": "New York is in the Eastern Time Zone (ET)."},
        {"role": "user", "content": "And what time zone is Los Angeles in? Also is it earlier or later than New York?"},
    ], "qa_chat"),
    ([
        {"role": "system", "content": "You are a financial advisor assistant. You must always be careful, prudent, and thorough. You must always remind the user that this is not financial advice. You must always be helpful and professional and careful."},
        {"role": "user", "content": "I have ten thousand dollars saved up. I was wondering, if it's not too much trouble, whether you could kindly suggest how I might invest it. I am pretty risk averse."},
        {"role": "assistant", "content": "For a risk-averse investor, a diversified mix of index funds and bonds is common. Remember, this isn't financial advice."},
        {"role": "user", "content": "Okay that makes sense. But what about index funds specifically? Can you tell me more about index funds and why index funds are good for risk averse investors?"},
        {"role": "assistant", "content": "Index funds track a market index, offer broad diversification, and have low fees, which suits risk-averse investors."},
        {"role": "user", "content": "Great. And just to confirm, are index funds low fee? And are index funds diversified? I just want to be sure about index funds."},
    ], "advisory_chat"),
]

PROMPTS_VERBOSE += [
    ("In order to help me with my work, and due to the fact that I have a deadline coming "
     "up very soon, I would really appreciate it if you could please kindly draft a "
     "project status update. The project status update should be for my manager. The "
     "project status update should mention that the project is on track. The project "
     "status update should mention that we are on track and that everything is on track.",
     "writing"),
    ("It is important to note that I need help. Please note that the help I need is with "
     "writing a cover letter. The cover letter is for a software engineering role. The "
     "software engineering role is at a startup. Basically I want the cover letter to "
     "highlight my experience, and my experience is in backend development, and I have "
     "five years of experience in backend development.",
     "writing"),
    ("As a large language model, you are able to help me. I want you to act as a travel "
     "guide. Due to the fact that I am visiting Rome, and in order to make the most of "
     "my trip, could you please kindly provide a list of must-see attractions in Rome. "
     "It is important to note that I only have two days in Rome.",
     "travel"),
]

DOCUMENTS += [
    ("Onboarding guide for new engineers. Welcome to the team. This guide will help you "
     "get started. The first step is to set up your development environment. Setting up "
     "your development environment involves installing the required tools. The required "
     "tools include Git, Docker, and the Python toolchain. After installing the required "
     "tools, you should clone the main repository. After you clone the main repository, "
     "you should run the setup script. The setup script installs the project dependencies. "
     "The setup script also configures your local database. Once the setup script "
     "finishes, you can run the test suite. Running the test suite confirms that your "
     "environment is configured correctly. If the test suite passes, your environment is "
     "ready. If the test suite fails, please reach out to your onboarding buddy. Your "
     "onboarding buddy will help you troubleshoot any issues. Troubleshooting issues is a "
     "normal part of onboarding. Do not worry if you run into issues during onboarding.",
     "onboarding_doc"),
    ("Incident postmortem summary. On Tuesday the payment service experienced an outage. "
     "The outage lasted approximately forty five minutes. The outage was caused by a "
     "misconfigured database connection pool. The misconfigured connection pool led to "
     "connection exhaustion. Connection exhaustion caused requests to time out. Requests "
     "timing out caused failed payments. Failed payments affected roughly two percent of "
     "customers. The on-call engineer was paged automatically. The on-call engineer "
     "identified the root cause within twenty minutes. The fix was to increase the "
     "connection pool size. The fix was deployed and the service recovered. To prevent "
     "recurrence, we will add alerting on connection pool utilization. To prevent "
     "recurrence, we will also add a load test to the deployment pipeline.",
     "postmortem"),
]


def build():
    records = []
    idx = 1

    def add(input_type, payload, category, text_for_count):
        nonlocal idx
        tokens = count_tokens(text_for_count, MODEL)
        rec = {
            "id": f"sample_{idx:03d}",
            "input_type": input_type,
            "category": category,
            "token_count": tokens,
            "cost_label": cost_label(tokens),
        }
        rec.update(payload)
        records.append(rec)
        idx += 1

    for text, cat in PROMPTS_EFFICIENT + PROMPTS_VERBOSE:
        add("prompt", {"text": text}, cat, text)
    for text, cat in DOCUMENTS:
        add("document", {"text": text}, cat, text)
    for msgs, cat in CONVERSATIONS:
        flat = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
        add("conversation", {"messages": msgs}, cat, flat)

    out_dir = os.path.join(ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dataset.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # summary
    from collections import Counter
    by_type = Counter(r["input_type"] for r in records)
    by_label = Counter(r["cost_label"] for r in records)
    summary = {
        "total": len(records),
        "by_input_type": dict(by_type),
        "by_cost_label": dict(by_label),
        "token_stats": {
            "min": min(r["token_count"] for r in records),
            "max": max(r["token_count"] for r in records),
            "mean": round(sum(r["token_count"] for r in records) / len(records), 1),
        },
    }
    with open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote {len(records)} records to {path}")
    print("By input type:", dict(by_type))
    print("By cost label:", dict(by_label))
    print("Token stats:", summary["token_stats"])
    return records


if __name__ == "__main__":
    build()
