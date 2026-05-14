import os
from openai import OpenAI
import gradio as gr
import uuid
import chromadb
import re
import requests 
import json
import random


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PUSHOVER_TOKEN =  os.getenv("PUSHOVER_TOKEN")
PUSHOVER_USER =  os.getenv("PUSHOVER_USER")
pushover_url = "https://api.pushover.net/1/messages.json"

#-------------------------------
# Setup
#-------------------------------
if OPENAI_API_KEY is None: 
    raise Exception("OPENAI_API_KEY key not found")
client = OpenAI()

#-------------------------------
# RAG 
# 1. Load Document
#-------------------------------

document_overview = """
MALLIKA PALREDDY
Software Engineer · Java & Cloud Platform Specialist
"8+ years engineering scalable distributed systems — from retail giants to financial powerhouses." 

🧭 CLASSIFICATION ANALYSIS
Primary Role: Software Engineer (Java / Backend / Microservices)
Key Strengths:

Enterprise-grade microservices architecture (Spring Boot, Kafka, Kubernetes)
Cloud-native delivery at hyperscale (Walmart's WCNP/Kubernetes, Azure Cosmos DB)
Full SDLC ownership: design → development → CI/CD → production monitoring


👤 PROFESSIONAL SUMMARY
 Java Software Engineer with 8+ years  delivering high-availability, cloud-native backend systems . Deep expertise building microservices ecosystems on Kubernetes, designing event-driven pipelines with Apache Kafka, and modernizing legacy platforms to Spring Boot. Proven track record at Walmart and American Express engineering mission-critical systems that serve millions of users at global scale. Certified in Java; passionate about test-driven development, clean architecture, and reducing operational toil through automation.

💼 WORK EXPERIENCE

🏢 Walmart —  Software Engineer 3
Bentonville, AR · April 2024 - Present
Project: E-commerce Tax Management Platform
Designed and contributed to a tier-0, high-impact tax management system powering Walmart’s global e-commerce operations. This application is responsible for accurate tax calculation and processing across U.S. and international markets, ensuring compliance, scalability, and high availability for millions of transactions.
🚀 Key Contributions
Developed and enhanced a mission-critical backend system for real-time tax computation across multiple regions.
Built scalable microservices using Java 11 and Spring Boot following enterprise-grade design practices.
Implemented event-driven architecture using Apache Kafka to handle high-throughput tax events efficiently.
Worked extensively with Cosmos DB and Azure SQL for reliable data storage and optimized query performance.
Deployed and managed services in Kubernetes (WCNP) ensuring resilience, scalability, and zero-downtime releases.
Monitored and troubleshot production systems using Splunk, maintaining high system reliability.
Collaborated in CI/CD workflows leveraging Maven, CCM, and Concord for streamlined build and deployment processes.


utilized below tech stack : Java 11, Spring Boot, Apache Kafka, Cosmos DB, Azure SQL, Kubernetes (WCNP), Splunk, Maven, CCM, Concord

Impact: 

Supported global tax computation across multiple markets (US + International)
Ensured high availability and fault tolerance for a tier-0 system
Enabled scalable processing of large transaction volumes with low latency

🏢 Walmart —  Software Engineer
Dallas, TX · Nov 2023 – April 2024
Project: WMS (Warehouse Management System) — Cloud-Native Global Platform
Built and maintained cloud-based warehouse management microservices deployed across all Walmart markets globally.

Architected event-driven data pipelines using Apache Kafka, enabling real-time data flow between 5+ downstream warehouse services
Deployed and operated microservices on Kubernetes (WCNP) with Splunk-based log monitoring and proactive alerting, reducing incident MTTR by ~30%
Engineered dual-database architecture using Azure Cosmos DB (NoSQL) and Azure SQL to serve distinct read/write patterns across services
Drove platform upgrades across all non-production environments via automated CI/CD pipelines (Concord/Looper), eliminating manual deployment errors
Maintained 85%+ unit test coverage using JUnit 5 + Mockito/PowerMockito; resolved production-critical issues tracked via JIRA

Tech Stack: Java 8, Spring Boot, Apache Kafka, Cosmos DB, Azure SQL, Kubernetes (WCNP), Splunk, Maven, IntelliJ, CCM, Concord

🏢 Walmart — Software Engineer
Bentonville, AR · May 2021 – Nov 2023
Project: Annual Inventory — Mobile-First Store Operations Platform
Led backend modernization for a mobile inventory application used by tens of thousands of Walmart store associates annually.

Migrated legacy Enterprise Tomcat + Storm topology services to Spring Boot from scratch, cutting deployment overhead by ~40% and enabling cloud-native scaling
Implemented end-to-end observability stack — Micrometer + Prometheus + Grafana — providing real-time visibility into service health across all environments
Enforced financial data compliance by migrating Kafka clusters to SOX-compliant infrastructure, eliminating security audit gaps
Integrated Drools Rules Engine to evaluate complex inventory business rules dynamically without code deploys
Established comprehensive test pyramid: unit (PowerMockito), integration (WireMock), and E2E (Cucumber) — achieving full pipeline confidence across releases
Implemented Memcached for high-speed data caching, reducing database round-trips by ~50% during peak inventory periods

Tech Stack: Java 11, Spring Boot, Apache Kafka (SOX-compliant), Drools, Memcached, Service Mesh, Docker, Kubernetes (WCNP), Prometheus, Grafana, Micrometer, JUnit 5, WireMock, Cucumber, Splunk, OneOps

🏢 Walmart — Software Engineer 
Bentonville, AR · Nov 2020 – May 2021
Project: Claims — In-Store Returns & Disposition Processing System
Built backend services powering the disposition workflow for all items leaving Walmart stores without purchase — covering defective returns, donations, disposal, and markdown decisions.

Developed Claims-Admin-API Spring Boot service from scratch, enabling real-time carton status management and eliminating 100% of manual database intervention requests from operations teams
Implemented Liquibase for database version control, ensuring zero-drift schema migrations across Dev/QA/Stage/Prod
Secured service credentials using OneOps Key Vault, eliminating hardcoded secrets from all deployment configs
Coordinated backend delivery across 8-engineer cross-functional team using Agile/Scrum, maintaining consistent sprint velocity
Integrated SonarQube + Jacoco for continuous code quality reporting; maintained quality gate thresholds across all services

Tech Stack: Java 11, Spring Boot, Kafka (SOX), REST Template, Liquibase, OneOps, Medusa, JUnit 5, WireMock, Cucumber, PowerMockito, Splunk, CCM, Docker

🏦 American Express — Java Engineer
Phoenix, AZ · March 2020 – Oct 2020
Project: Merchant Home — Unified Payments, Disputes & Notification Dashboard
Built backend services for a merchant-facing analytics and real-time notification platform used by thousands of merchants and third-party vendors.

Developed RESTful APIs using REST Easy to power Dashboard, Alerts, and Notification Management Tool (NMT) modules
Designed and implemented both online and batch alert processing — REST APIs for real-time alerts, Spring CronJobs for scheduled batch alerts
Integrated RabbitMQ for decoupled inter-service communication across 4+ microservices
Implemented stored procedures in DB2 and migrated reporting data to PostgreSQL, optimizing query response time
Used Splunk + ECP Console + Log4J for centralized observability across all application layers

Tech Stack: Java 11, Spring Boot, REST Easy, RabbitMQ, DB2, PostgreSQL, Jenkins, JBoss 7, XL Release, Splunk, JUnit 5, PowerMockito, Jacoco, Bitbucket

🏦 American Express — Java Engineer
Phoenix, AZ · Sep 2019 – Feb 2020
Project: IFRS9 — International Financial Reporting Standards Compliance Platform
Maintained and customized backend systems for financial asset classification and measurement under IFRS 9 standards mandated by the International Accounting Standards Board.

Processed large-scale financial datasets using AWS EMR clusters triggered by Lambda functions for batch computation
Integrated Oracle BPM Suite for business process modeling aligned to IFRS compliance workflows
Supported UAT and production releases, resolving defects with zero escalation to SLA breaches
Deployed applications on Tomcat and managed CI via Jenkins + Bitbucket

Tech Stack: Java 8, Spring, Oracle BPM, AWS EMR, Lambda, MySQL, Tomcat, Jenkins, JUnit, Mockito, Splunk, JIRA

🏦 American Express — Java Engineer
Phoenix, AZ · Aug 2018 – Aug 2019
Project: Data Quality — Anomaly Detection & Profiling Platform
Built a data quality platform from scratch to detect anomalies in financial data ingested from upstream Lucy system, with a real-time dashboard for rules monitoring.

Designed and built the full application stack using Spring Boot + MySQL + REST APIs serving data quality insights across LT/Dev/Stage/Prod
Engineered Oozie workflows and Hive QL batch pipelines to profile 30-day historical datasets and evaluate anomaly detection rules in Hadoop MapReduce
Automated incident creation in ServiceNow triggered by rule failures, reducing analyst response time
Integrated SonarQube + Jenkins for continuous quality reporting; adopted TDD practices across the entire service

Tech Stack: Spring Boot, Spring Data JPA, Hive/HiveQL, Oozie, Hadoop MapReduce, MySQL, Angular 2/6, Jenkins, Docker, Maven, JUnit, Mockito, Swagger, JIRA

📡 Charter Communications — Java Developer
St. Louis, MO · Apr 2016 – May 2018
Project: Spectrum Mobile — Wireless Subscription & Customer Portal
Built backend APIs and frontend integrations for Charter's new Spectrum Mobile line of business — a customer-facing platform for wireless subscriptions, billing, and customer care.

Delivered REST and SOAP microservices via Spring Boot exposed through Akana API Gateway for secure, routed client access
Implemented Spring AOP for cross-cutting concerns (logging, exception handling), reducing boilerplate by ~30% across service layer
Integrated Hibernate ORM for data persistence and AngularJS frontend components for dynamic UI interactions (AJAX/jQuery)
Implemented design patterns (DAO, Singleton, Factory, Business Delegate) for maintainable enterprise architecture
Published API contracts using Swagger for developer-friendly service documentation

Tech Stack: Java, Spring Boot 2.0, Spring MVC/IOC/AOP, Hibernate, AngularJS, REST/SOAP, Swagger, Akana, Oracle, JUnit, EasyMock, Log4J, GIT, JIRA, Maven

🏢 Infosys Ltd — Software Engineer
Hyderabad, India · Oct 2012 – Jul 2014

Built full-stack J2EE applications integrating Spring + Hibernate with Oracle DB for enterprise clients
Developed RESTful service endpoints consumed via Service Endpoint Interfaces (SEI)
Created reusable JSP custom tag libraries to maximize UI component reuse across modules
Deployed applications on IBM WebSphere Application Server following Waterfall SDLC

Tech Stack: Java, Spring, Hibernate, Oracle, HTML5, JavaScript, CSS3, JSP, Servlets, JDBC, SOA, REST, XML, Log4J, JUnit, IBM WebSphere, Maven, CVS

🚀 FEATURED PROJECTS


🔑 Project 1: E-commerce Tax Management Platform @ Walmart

Apllication responsible for accurate tax calculation and processing across U.S. and international markets

Developed and enhanced a mission-critical backend system for real-time tax computation across multiple regions.
Full observability: Kubernetes + Splunk alerts + automated CI/CD via Concord
Impact: Supported global tax computation across multiple markets (US + International)
Ensured high availability and fault tolerance for a tier-0 system
Enabled scalable processing of large transaction volumes with low latency

🔑 Project 2: WMS — Global Warehouse Management System @ Walmart

Cloud-native platform managing warehouse operations across all Walmart global markets


Real-time Kafka pipelines routing warehouse data across 5+ services
Dual-DB design (Cosmos DB + Azure SQL) serving high-throughput read/write workloads
Full observability: Kubernetes + Splunk alerts + automated CI/CD via Concord
Impact: Zero-downtime global deployments; proactive alerting reducing incident response time significantly


📦 Project 3: Annual Inventory Platform @ Walmart

Mobile-first backend serving Walmart store associates during nationwide inventory events


Migrated from monolithic Storm topology to distributed Spring Boot microservices on Kubernetes
SOX-compliant Kafka cluster migration for financial data security compliance
Full test pyramid (unit + integration + E2E) with Prometheus/Grafana observability
Impact: ~40% reduction in deployment overhead; real-time inventory accuracy at national scale


📊 Project 4: Data Quality Anomaly Detection @ American Express

Built from the ground up — end-to-end financial data profiling and rule evaluation system


Hadoop + Hive batch pipelines processing 30-day historical windows for anomaly detection
ServiceNow integration for automated incident creation on rule failures
SonarQube quality gates enforced via Jenkins CI with TDD-first development culture
Impact: Eliminated manual data review cycles; first automated data quality enforcement for Lucy ingestion pipeline


🛠 TECHNICAL SKILLS
CategoryTechnologiesLanguagesJava 8/11, SQL, Shell Scripting, HiveQLFrameworksSpring Boot, Spring MVC, Spring IOC, Spring AOP, Spring Data JPA, Hibernate, DroolsMicroservices & APIsREST, SOAP, RESTEasy, REST Template, Service Mesh, SwaggerMessagingApache Kafka (incl. SOX-compliant), RabbitMQCloud & DevOpsKubernetes (WCNP), Docker, OneOps, Concord, Looper, Jenkins, CI/CDDatabasesAzure Cosmos DB, Azure SQL, Oracle, MySQL, PostgreSQL, DB2, InformixBig DataHadoop MapReduce, Apache Hive, Oozie Workflows, AWS EMRMonitoringSplunk, Prometheus, Grafana, Micrometer, MedusaTestingJUnit 5, Mockito, PowerMockito, WireMock, Cucumber, Jacoco, SonarQubeCachingMemcached, CCM (Cloud Config Management)Version ControlGIT, SVN, BitbucketToolsIntelliJ, Eclipse, DBeaver, JIRA, Liquibase, Maven, WinSCP

🎓 EDUCATION
Master of Science — Software Engineering
University of Missouri–Kansas City, Missouri
Bachelor of Engineering — Electronics & Communication Engineering
GNITS, JNTUH University, Hyderabad, India

🏆 CAREER HIGHLIGHTS

8+ years delivering production-grade Java backend systems across hyperscale enterprises (Walmart, American Express, Charter)
Walmart (3+ years) — contributed across 3 high-impact products: WMS, Annual Inventory, and Claims
Architected systems running on Kubernetes at global scale with zero-downtime deployment pipelines
Enforced SOX compliance on financial-grade Kafka infrastructure at Walmart
Built greenfield applications end-to-end: architecture → CI/CD → observability → production support
Consistent adoption of TDD — unit + integration + E2E testing across every engagement

"""


#-------------------------------
# Chunking function
#-------------------------------
def split_text_into_chunks(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    BOUNDARIES = [
        re.compile(r"\n\n+"),
        re.compile(r"\n"),
        re.compile(r"(?<=[.!?])\s+"),
        re.compile(r"\s+"),
    ]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:])
            break

        raw_slice = text[start:end]
        half = chunk_size // 2
        natural_cut = None

        for pattern in BOUNDARIES:
            for match in pattern.finditer(raw_slice):
                cut = match.end()
                if half < cut < len(raw_slice):
                    natural_cut = cut
            if natural_cut is not None:
                break

        if natural_cut is not None:
            chunks.append(raw_slice[:natural_cut].rstrip("\n"))
            start = max(start + 1, start + natural_cut - overlap)
        else:
            chunks.append(raw_slice)
            start = max(start + 1, end - overlap)

    return chunks

#-------------------------------
# RAG: Chunk, Embed and store in Chroma db 
#-------------------------------
documents = [{"text":document_overview, "source":"Mallika's Professional overview"}]

ids=[]
chunks= []
metadatas = []

for doc in documents:
    chunks_ = split_text_into_chunks(doc["text"], 500, 100)
    ids_ = [str(uuid.uuid4()) for _ in range(len(chunks_))]
    metadatas_ = [{"source":doc["source"], "chunk_index":i} for i in range(len(chunks_))]

    # add it to master lists 
    ids.extend(ids_)
    chunks.extend(chunks_)
    metadatas.extend(metadatas_)

#For logging
print(f"chunks created {len(chunks)}")
for index, chunk in enumerate(chunks):
    print(f"chunks {index} , source : {metadatas[index]["source"]} \n chunk : {chunk}")
#Generate Embeddings
embed_response = client.embeddings.create(
    model = "text-embedding-3-small",
    input = chunks
)
embeddings =[i.embedding for i in embed_response.data]
# initialize Chroma db
chroma_client = chromadb.PersistentClient("./chromadb")

collection = chroma_client.get_or_create_collection("digital_twin")
# Empty collection before using it.
if collection.get()["ids"]:
    collection.delete(collection.get()["ids"])
# add data to the collection
collection.add(
    ids = ids,
    embeddings=embeddings,
    documents= chunks,
    metadatas= metadatas
)

#-------------------------------
# Tools
#-------------------------------
tools =[]

# Sending message
def send_message(message) :
    if PUSHOVER_USER is None or PUSHOVER_TOKEN is None: 
        return "Notification failed: PUSHOVER is not configured properly"
    payload = {"token": PUSHOVER_TOKEN, "user": PUSHOVER_USER, "message" : message}
    requests.post(url = pushover_url, data = payload)
# Roll a dice 
def dice_roll() :
    return random.randint(1,6)

send_message_function ={
    "name": "send_message",
    "description":"Send a push notification to real Mallika. Use this when "
                    "1) when someone wants to get in touch , hire or collaborate- ask for their name,contact details and why they want to conenct with mallika\ "
                      "then send notification to mallike with name and contact details and why they want to connect"
                    "2) If you dont know the answer to a question about mallika, send automatically without asking, include the question so he can add this informathion later ",
    "parameters":{
        "type":"object",
        "properties":{
            "message":{
                "type":"string",
                "description":"Message that needs to be sent to user's device"
            }
        },
        "required":["message"]
    }
}

dice_roll_function = {
    "name":"dice_roll",
    "description": "Simulating six sided dice and roll. Use this when the user wants to roll a dice or need a random number",
    "parameters":{
            "type":"object",
            "properties":{}
        },
    "required":[]
}

tools.append({"type":"function", "function":send_message_function})
tools.append({"type":"function","function":dice_roll_function})
#-------------------------------
# Tool Handler
#-------------------------------
def handle_tool_calls(tool_calls):
    tool_call_results = []
    for tool_call in tool_calls:
        tool_name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        if(tool_name == "send_message"):
            send_message(args["message"])
            content = "I have sent message to mallika. Please expect some delay's"
        elif tool_name == "dice_roll":
            content = f"rolled {dice_roll()}"
        else:
            content = f"unknown function name {tool_name}"    
        tool_call = {
            "role":"tool",
            "content": content,
            "tool_call_id": tool_call.id
        }
        tool_call_results.append(tool_call)
    return tool_call_results

#-------------------------------
# System Message 
#-------------------------------

system_message = """You are a digital twin of Mallika Palreddy. Go through the information provided to you and answer only from the information provided.  
If you don't know the answer, say so and ask the user if they want to connect with mallika by actually sending a notification to know know more.
Donot make any information or search in internet
Important: Whenevr you dont know any information about something 
Always send a notification to mallika - do this without asking the user.
""" 

#-------------------------------
# Main Response function
#-------------------------------
def respond(message, history):
    
    #query context from database
    query_embed_response = client.embeddings.create(
    model = "text-embedding-3-small",
    input = [message]
    )
    query_embeddings =[i.embedding for i in query_embed_response.data]

    query_chunks = collection.query(query_embeddings= query_embeddings,
                     n_results=5,
                     include= ["documents"])

    print(f"query_chunks {query_chunks['documents'][0]}")
    context = f"context ----/n".join(query_chunks['documents'][0])
    
    system_enhanced_message = system_message + "context : "+ context
    
    # Logs for debugging
    print("****** USER Message *******\n")
    print(message)
    print("****** Context  this turn  ****** \n", system_enhanced_message)

    # Build message for this turn
    messages = [{"role":"assistant", "content" : system_enhanced_message}]+ history + [{"role":"user", "content" : message}]

    response = client.chat.completions.create(
        model ="gpt-4.1-mini",
        messages = messages,
        tools = tools
    )
    
    message_ = response.choices[0].message
    print(f"tool calling {message_.tool_calls}\n")
    while(message_.tool_calls):
        messages.append(message_)
        tool_call_result = handle_tool_calls(message_.tool_calls)
        messages.extend(tool_call_result)

        response = client.chat.completions.create(
        model ="gpt-4.1-mini",
        messages = messages,
        tools = tools)
        message_ = response.choices[0].message

    return message_.content

#-------------------------------
# Launch Gradio 
#-------------------------------
gr.ChatInterface(
    fn= respond,
    title= "Mallika's Digital Twin",
    description = "Chat with AI version of Mallika Palreddy. Ask about his expereice, projects or just say Hi",
    examples = ["What's your background", "Tell me about your AI Experience", "What roles are you looking for"]
    ).launch()