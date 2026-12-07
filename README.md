# Retail Basket Analysis

A Streamlit market basket analytics application featuring Apriori frequent-itemset mining, association rules, and product frequency insights.

## Install

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL printed in your terminal (typically http://localhost:8501).

## Data format

One CSV row per transaction line:

```csv
transaction_id,product,quantity,unit_price,date
ORD-1,Bread,1,3.99,2026-01-01
ORD-1,Butter,2,4.99,2026-01-01
ORD-2,Milk,1,2.99,2026-01-02
```

Select the order and product columns from the sidebar. Quantity and price are optional and used only for a revenue estimate. Multiple rows of the same product within one transaction count as one product occurrence for association analysis.

## How it works

Apriori identifies itemsets with support above the chosen threshold. The application then enumerates association rules and calculates support, confidence, lift, and leverage. A configurable candidate limit prevents explosive growth on high-cardinality data. This is an educational, single-process implementation intended for small-to-medium datasets; it is not optimized for millions of transactions.

## Privacy and limitations

- Data is processed on the Streamlit server; run locally for sensitive data.
- The synthetic demo is for testing only.
- Rules describe correlations, not causal relationships or guaranteed sales improvements.
- Revenue is the sum of nonnegative quantity times nonnegative unit price, if both are selected; discounts and refunds are not modeled.
- No external APIs are used.

## License

MIT License. Copyright (c) 2026. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, subject to inclusion of this copyright and permission notice. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
