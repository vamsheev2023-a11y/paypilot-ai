# SAP HCM US Payroll Reference Guide (Sample Knowledge Base)

[Page 1]
## 1. Overview of SAP US Payroll Schema U000

The standard SAP HCM US Payroll driver is **RPCALCU0** (transaction **PC00_M10_CALC**), which executes the main US payroll schema **U000**.
Schema **U000** orchestrates the end-to-end gross-to-net payroll calculation by calling specialized subschemas in sequence:

- **UIN0**: Initialization of payroll (sets payroll parameters, reads payroll control record PA03, initializes tables).
- **UBD0**: Basic Data processing (reads infotypes IT0000, IT0001, IT0002, IT0007, IT0008 via function **WPBP** and **P0008**, populates Work Center/Basic Pay table **WPBP**).
- **UT00**: Gross Time Management & Wage Type Valuation (reads time wage types from ZL/Time Evaluation, processes **IT0014** Recurring Payments/Deductions via **P0014** and **IT0015** Additional Payments via **P0015**, performs valuation bases).
- **UAL0**: Factoring and Storage (proration/factoring using PCRs like **XPPF** / **UPPF** for partial-period factors, storing gross results in RT).
- **UDD0**: Deductions, Arrears, and Priorities (processes voluntary and involuntary deductions, benefits, **IT0194** Garnishments, and manages arrears table **ARRRS** and **DDNTK**).
- **UTX0**: US Tax Calculation (calls function **USTAX**, integrates with **BSI TaxFactory** to compute federal, state, local, Social Security/OASDI, and Medicare taxes).
- **UNN0**: Net Payments, Retroactive Accounting, and Bank Transfers (calculates net pay **/559** and **/560**, processes retro differences **/551** and **/552**, and builds payment table **BT**).
- **UEND**: Final Processing (stores cluster **RU** results in **PCL2**).

[Page 2]
## 2. Payroll Functions, Operations, and Personnel Calculation Rules (PCRs)

In SAP Payroll, schemas, functions, operations, and PCRs work together in a clear hierarchy:

- **Schema**: A sequence of executable steps (functions and subschemas) that defines the overall payroll calculation flow (e.g., **U000**).
- **Payroll Function**: A built-in ABAP program/routine called inside a schema (e.g., **WPBP**, **PIT**, **PRT**, **ACTIO**, **P0014**, **P0015**, **USTAX**). Functions read and update internal payroll tables such as **IT** (Input Table), **OT** (Output Table), **RT** (Results Table), **WPBP**, and **CRT** (Cumulation Results Table).
- **PCR (Personnel Calculation Rule)**: A configurable rule (maintained in **PE02**) that contains decision trees and calculation logic executed by functions like **PIT** (Process Input Table), **PRT** (Process Results Table), or **ACTIO**.
- **Payroll Operation**: An atomic instruction used inside a PCR to inspect fields, perform arithmetic, or route wage types (e.g., **AMT**, **NUM**, **RTE**, **ADDWT**, **OUTWP**, **VWTCL**, **ELIMI**, **ZERO=**).

Example flow: Schema `U000` calls subschema `UAL0`, which calls function `PIT` with PCR `U010`. Inside `U010`, operation `VWTCL 01` checks Processing Class `01` of each wage type in `IT` and branches accordingly before writing results with `ADDWT *`.

[Page 3]
## 3. Wage Types and Processing, Cumulation, and Evaluation Classes

Wage types in SAP US Payroll are categorized into:
- **Dialog (Primary) Wage Types**: Customer-configured wage types (typically `0000`–`9999`) entered in infotypes (IT0008, IT0014, IT0015) or generated from time evaluation.
- **Technical (Secondary) Wage Types**: System-delivered wage types starting with `/` (e.g., `/101` Total Gross, `/102` Regular Earnings, `/401` Federal Withholding Tax, `/403` OASDI Employee, `/405` Medicare Employee, `/550` Statutory Net Pay, `/551` Recalculation Difference, `/552` Subsequent Adjustment from Previous Period, `/559` Bank Transfer, `/560` Payment Amount).

Each wage type is controlled in table **T512W** by three key class types:

1. **Processing Classes (PC)**: Control *how* a wage type is processed during payroll calculation inside PCRs (e.g., PC `01` assignment to valuation bases, PC `10` mark wage types for factoring/proration, PC `20` cumulation and storage at end of gross part, PC `71` taxability/tax classification in US Payroll).
2. **Cumulation Classes (CC)**: Control *which* cumulation buckets (`/1xx` technical wage types) a wage type adds into (e.g., CC `01` -> `/101` Total Gross, CC `02` -> `/102`, CC `10` -> `/110` Net Payments/Deductions).
3. **Evaluation Classes (EC)**: Control *how* a wage type is grouped and displayed on outputs such as the Remuneration Statement (payslip), W-2 forms, or payroll journals (e.g., EC `02` for payslip grouping).

[Page 4]
## 4. US Tax Processing and BSI TaxFactory Integration

SAP US Payroll delegates statutory tax calculation to **BSI TaxFactory** via subschema **UTX0** and function **USTAX**:
- **Master Data Inputs**: Infotypes **IT0207** (Residence Tax Area), **IT0208** (Work Tax Area), **IT0209** (Unemployment State), and **IT0210** (Withholding Info W-4/W-5 — filing status, allowances, additional withholding, exempt flags).
- **Taxability Model**: Processing Class **71** and taxability model tables (**T5UTX**, **T5UTM**, **T5UTY**) determine which earnings and pre-tax deductions (e.g., 401(k), Section 125 medical) are subject to Federal, State, Local, OASDI, Medicare, and FUTA/SUTA.
- **BSI TaxFactory Role**: SAP sends gross taxable wages, pre-tax deductions, tax areas, and IT0210 withholding parameters to BSI TaxFactory. BSI applies current statutory tax formulas, brackets, and wage limits, returning calculated tax amounts as `/4xx` technical wage types (e.g., `/401` Federal Income Tax, `/403` Social Security, `/405` Medicare).
- **Reporting**: Year-end **Form W-2** and quarterly **Form 941** reconcile `/1xx` taxable wages and `/4xx` withheld taxes stored in **CRT** (Cumulation Results Table) and **TCRT** (Tax Cumulation Results Table).

[Page 5]
## 5. Retroactive Accounting in SAP US Payroll

Retroactive accounting occurs when a payroll-relevant master data or time change is entered with an effective date in a **previously accounted payroll period** (e.g., a retroactive pay raise, cost center change, or late overtime entry).

Key mechanisms:
- **Trigger**: Infotype changes before the **Earliest Retroactive Accounting Date** / **Accounted To** date in **IT0003** (Payroll Status — field *Earliest MD Change*).
- **Calculation**: The payroll driver **RPCALCU0** re-runs the prior period(s) using the updated master data to compute the new net pay, and compares it against the original payroll cluster result in **PCL2 (RU)**.
- **Difference Transfer**:
  - In the recalculated prior period, the net difference is stored in **`/551` (Recalculation Difference)** (and **`/553`** for difference to previous).
  - In the current payroll period, **`/552` (Subsequent Adjustment from Previous Period)** brings forward the net difference from `/551` so the employee's current **`/560` (Payment Amount)** reflects the retroactive adjustment without altering already-paid historical bank transfers.
- **Common Investigation Checks**: Verify IT0003 dates, compare `Original (A)` vs `Previous (P)` vs `Current (A)` results in **PC_PAYRESULT**, and inspect `/551` and `/552` in **RT**.
