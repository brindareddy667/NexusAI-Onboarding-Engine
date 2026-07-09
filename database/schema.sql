CREATE TABLE companies (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    company_name TEXT NOT NULL,

    company_email TEXT UNIQUE NOT NULL,

    company_domain TEXT,

    industry TEXT,

    hr_name TEXT,

    hr_email TEXT,

    hr_phone TEXT,

    logo TEXT,

    password_hash TEXT NOT NULL,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

);

CREATE TABLE employees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    company_id INTEGER NOT NULL,

    full_name TEXT NOT NULL,

    email TEXT UNIQUE NOT NULL,

    password_hash TEXT NOT NULL,

    role TEXT NOT NULL,

    first_login INTEGER DEFAULT 1,

    resume_path TEXT,

    resume_uploaded INTEGER DEFAULT 0,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    status TEXT DEFAULT 'INVITED',

    FOREIGN KEY(company_id)
        REFERENCES companies(id)
        ON DELETE CASCADE
);

CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    company_id INTEGER NOT NULL,

    file_name TEXT NOT NULL,

    file_path TEXT NOT NULL,

    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY(company_id)
        REFERENCES companies(id)
        ON DELETE CASCADE
);

CREATE TABLE roadmaps (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    employee_id INTEGER NOT NULL,

    status TEXT DEFAULT 'GENERATED',

    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY(employee_id)
        REFERENCES employees(id)
        ON DELETE CASCADE
);

CREATE TABLE tasks (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    roadmap_id INTEGER NOT NULL,

    step_number INTEGER,

    title TEXT,

    description TEXT,

    estimated_time TEXT,

    reference_name TEXT,

    reference_url TEXT,

    upload_required INTEGER DEFAULT 0,

    notes TEXT DEFAULT '',

    status TEXT DEFAULT 'PENDING',

    completed_at TIMESTAMP,

    FOREIGN KEY(roadmap_id)
    REFERENCES roadmaps(id)
    ON DELETE CASCADE
);

CREATE TABLE submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    task_id INTEGER NOT NULL,

    employee_id INTEGER NOT NULL,

    github_link TEXT,

    file_path TEXT,

    review_status TEXT DEFAULT 'PENDING',

    submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY(task_id)
        REFERENCES tasks(id)
        ON DELETE CASCADE,

    FOREIGN KEY(employee_id)
        REFERENCES employees(id)
        ON DELETE CASCADE
);

CREATE TABLE assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    employee_id INTEGER NOT NULL,

    score INTEGER,

    status TEXT,

    completed_at TIMESTAMP,

    strengths TEXT,
    weaknesses TEXT,
    suggestions TEXT,

    FOREIGN KEY(employee_id)
        REFERENCES employees(id)
        ON DELETE CASCADE
);


CREATE TABLE assessment_questions (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    assessment_id INTEGER NOT NULL,

    question TEXT,

    answer TEXT,

    employee_answer TEXT DEFAULT '',

    marks INTEGER DEFAULT 10,

    score INTEGER DEFAULT 0,

    feedback TEXT DEFAULT '',

    FOREIGN KEY(assessment_id)
    REFERENCES assessments(id)
    ON DELETE CASCADE

);

CREATE TABLE employee_profiles (

    id INTEGER PRIMARY KEY AUTOINCREMENT,

    employee_id INTEGER UNIQUE,

    first_name TEXT,
    last_name TEXT,

    dob TEXT,
    gender TEXT,

    phone TEXT,
    personal_email TEXT,

    department TEXT,
    reporting_manager TEXT,
    office_location TEXT,
    joining_date TEXT,

    current_address TEXT,
    city TEXT,
    state TEXT,
    pincode TEXT,

    emergency_name TEXT,
    emergency_relationship TEXT,
    emergency_phone TEXT,

    aadhaar_number TEXT,
    aadhaar_file TEXT,

    pan_number TEXT,
    pan_file TEXT,

    bank_name TEXT,
    account_number TEXT,
    ifsc TEXT,

    qualification TEXT,
    college TEXT,
    graduation_year TEXT,

    blood_group TEXT,
    languages TEXT,

    profile_photo TEXT,

    profile_completed INTEGER DEFAULT 0,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY(employee_id) REFERENCES employees(id)
);