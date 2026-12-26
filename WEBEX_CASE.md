# The Webex Case

The **Webex case** is the example request that Exercises 1-4 all use:

> "I'm E010 and Webex says I'm not licensed - can you help?"

## The story

Rachel Stein (E010) is a Customer Success Specialist who needs Webex for client meetings.
Webex says she has no license because NovaOps has used up its seats: **42 active against a
limit of 40**. It isn't a technical fault, so troubleshooting won't fix it. She needs an
access request that a human approves.

## What the assistant has to do

| Step | Question | Tool |
|---|---|---|
| 1 | Who is E010? | `get_employee` |
| 2 | Are any Webex seats free? | `check_software_subscription` |
| 3 | Is she allowed to have it, and who approves? | `list_policies`, `get_policy` |
| 4 | Is there a known fix? | `search_knowledge_base` |
| 5 | File the request, pending approval | `create_access_request` |

Filing the request **doesn't give her access**. It only creates a record with the status
`pending_approval`.

## Why the lesson uses it

It's one small request that needs several data sources, some reasoning, and one action that
changes data. Keeping the request the same lets you compare the designs:

| Exercise | How it handles the case |
|---|---|
| 1. LangChain | One ready-made agent does everything |
| 2. LangGraph basics | The same agent loop, built by hand as a graph |
| 3. Human in the loop | Pauses for approval before step 5 |
| 4. Parallel supervisor | Splits steps 1-4 among specialists, then files the request |

## How it connects to the homework

- **Task 2 (reflection loop):** this is the clear request that should finish in one round.
- **Task 3 (durable approvals):** the approval before step 5 survives closing the program.
- **Task 4 (router):** employees also ask about policies, VPN problems or colleagues, so the
  router first decides what kind of request it is. The Webex case becomes one of its five
  routes: `access_request`.
