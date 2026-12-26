# Discovery note: NDR rescue pilot for Dellivery

Sources: the client brief, the kick-off call, the 2,000 failed deliveries (11 to 16 December 2026),
the 300 sample chats, my own research online, and my own tests of the TMS sandbox.

## The problem

About 18% of cash-on-delivery parcels fail on the first attempt. A 40-person desk calls customers from
a spreadsheet and reaches about 35% of them, usually after the return has already started. Each return
costs the brand ₹150 to ₹200, and brands are leaving over it.

**The real problem is time.** Most of these deliveries can still be saved, but the desk gets to the
customer too late.

## Users

| User | What they do today | What they need |
| --- | --- | --- |
| Customer | Misses the call, or hears about it too late | A message in their own language, and a fix in a few replies |
| Fatima, NDR desk | Call from a spreadsheet | Only the chats that need a person, with the history |
| Ritu, operations | Answers to the brands for returns | Every chat, how many were rescued, and the cost of each |
| Karan, TMS engineer | Protects a slow, old system | At most 30 requests a minute, and no double booking |
| Legal and brands | Carry the risk | No personal data in other companies' AI logs, STOP respected, no promises of money |

## Today's process, and what changes

Each parcel has one AWB, the number that the courier, the TMS and my chat all use for it.

| Step | Today | With the agent |
| --- | --- | --- |
| 1. Delivery fails | Courier records the reason. The desk works from a spreadsheet | Agent reads it from the TMS |
| 2. Contact | By phone, 35% reached, often too late | By chat, to meet the 30-minute goal |
| 3. Fix | New day, new address or return | The same, plus online payment |
| 4. Tell the courier | The desk passes it on | Saved in the TMS and checked there |
| 5. No answer | Another attempt, or a return | One reminder, then a person |

**From my own research online, not from the client:** the client told me only about the spreadsheet, the
calls and the 35%. The other "today" steps come from
[a public guide to NDRs in India](https://www.fretron.com/commerce-glossary/ndr-non-delivery-report/),
which also says that couriers allow only a few attempts.

**From the data:** 51% of these parcels (1,015) have already failed twice, so the next contact may be the
last chance.

## What the 2,000 failed deliveries show

| Reason | Parcels | Share | What my agent offers |
| --- | --- | --- | --- |
| Customer not reachable | 757 | 38% | A new slot |
| Address problem | 462 | 23% | Correct the address |
| Asked for a later day | 270 | 13.5% | A new slot |
| Refused | 266 | 13% | A new slot, or a return if they insist |
| No cash ready | 245 | 12% | Pay online |

- **87% were not refused**, so there is something to fix.
- **Address problems are three different problems:** the pincode does not match (176), the house number
  is missing (151), or a landmark is needed (135). The first message offers the fix that fits.

## What I found that changed the design

| Finding | What I did |
| --- | --- |
| Karan said the TMS removes duplicates if I send an `Idempotency-Key`. In my test the sandbox ignored it. It can also save a change and still return an error | I read the parcel before every save, and call it done only when the parcel shows it |
| The TMS goes down, sometimes for hours | The customer's choice is kept and tried again for up to 24 hours |
| The webhook drops events | I read the list of failed deliveries on a timer |
| 613 customers (31%) have no language on record, and Hinglish is never listed, although half the northern customers use it | Without a language, the chat starts in English and follows what the customer writes |
| Someone once offered 10% off, and the brand billed Dellivery | Code checks every reply and removes any promise of a refund or discount |

## Scope

**In:** a WhatsApp-style chat in English, Hindi, Hinglish and Tamil; new slot, address, online payment
and return; saving in the TMS; one reminder, then a person; an ops console with take-over and cost;
rules for each brand.

**Out for now:** a real WhatsApp number, phone calls, and choosing the courier's route. On the live
demo, automatic messaging of every new failed delivery is built but switched off, so that 2,000
sandbox customers are not messaged at once.

## Assumptions, and questions for the client

| I assumed | Question |
| --- | --- |
| The reminder goes after 1 hour, and a person gets the chat 1 hour later | Does this suit the desk? |
| Today's slots close at 12 PM, 4 PM and 8 PM | When does each courier run really leave? |
| An angry customer is offered a person first, and is handed over if it happens again | Should the chat end at once instead? |
| STOP covers every parcel of that customer, for all brands | Does Legal agree? |
| The live TMS behaves like the sandbox | Does it act on the `Idempotency-Key`? |
| My masking model may read real text on a GPU that I rent | Does Legal accept this, or must it run on Dellivery's servers? |

## Success

**The client's targets for 4 weeks:** returns from 31% to below 24%, re-attempt success above 70%, and
a median time to resolve under 2 hours.

**My test on the 300 sample chats:** 297 right, no change saved twice, and about ₹1 for each delivery
fixed, against the ₹10 that Ritu named as the point where finance needs an explanation.
