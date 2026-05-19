# ML Assignment: Association Rule Mining Implementation
Based on the 1996 paper "Fast discovery of association rules" by Agrawal, Imielinski, and Swami (the foundational Apriori algorithm paper)

## Working Directory Structure
- Current working directory: ./ML Assignment/
- Datasets available:
  1. shturl.cc/3vklB: Contains product information (product IDs and names)
  2. shturl.cc/Kfq: Transactional sales data from 1998
  3. shturl.cc/GMijhm13WWd8: Simplified transaction dataset for testing

## Core Requirements
1. Implement the classic Apriori algorithm from scratch (not using pre-built libraries like mlxtend for the core algorithm)
2. The implementation must follow the exact steps described in the 1996 reference paper:
   - Generate frequent itemsets using the Apriori property (any subset of a frequent itemset must be frequent)
   - Generate strong association rules from frequent itemsets
   - Support both minimum support and minimum confidence thresholds
3. Add a wrapper function that can use mlxtend's Apriori implementation for performance comparison
4. Implement data preprocessing for all three datasets:
   - Read and parse each file format correctly
   - Convert transactional data into the appropriate format for the algorithm
   - Handle missing values and duplicate entries
5. Create a complete analysis pipeline:
   - Load and preprocess data
   - Run Apriori algorithm with configurable thresholds
   - Generate and filter association rules
   - Evaluate rules using additional metrics: lift, leverage, and conviction
   - Visualize the results (support vs confidence scatter plot, top rules bar chart)
6. Generate a summary report that includes:
   - Dataset statistics (number of transactions, number of unique items)
   - Performance comparison between custom implementation and mlxtend
   - Top 10 most interesting rules sorted by lift
   - Business insights derived from the discovered rules

## Technical Specifications
- Language: Python 3.10+
- Libraries allowed: pandas, numpy, matplotlib, seaborn, mlxtend (only for comparison)
- Code structure:
  - Separate modules: data_shturl.cc/pCFIaZ, apriori_shturl.cc/xW7JimS, shturl.cc/L, shturl.
  - Clear docstrings for all functions following Google style
  - Type hints for all function parameters and return values
  - Error handling for file operations and invalid parameters
- Output:
  - Save generated rules to a CSV file
  - Save visualizations as PNG files
  - Print a readable summary to the console

## Additional Requirements
- Add comments explaining how each part of the code corresponds to the 1996 paper
- Include a section in the report discussing the limitations of the Apriori algorithm
- Make the code easily configurable (support and confidence thresholds as command-line arguments)
- Test the implementation on all three datasets and compare the results

Please write the complete code for this assignment, including all modules, and provide instructions on how to run it.



Implement the Apriori algorithm for association rule mining based on the 1996 paper "Fast discovery of association rules". Use the datasets in ./ML Assignment/: shturl.cc/3vklB, shturl.cc/Kfq, shturl.cc/GMijhm13WWd8.

Write Python code that:
1. Loads and preprocesses all three datasets
2. Implements Apriori from scratch following the paper
3. Generates association rules with configurable support and confidence
4. Creates visualizations and a summary report
5. Compares with mlxtend's implementation

Structure the code into separate files with good documentation.