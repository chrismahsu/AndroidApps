The python scripts in this folder are used to perform the analyses in a submitting paper. 

Note that the Matched Dataset in the analyses was created on-the-fly. 
In the machine for processing and analyzing the data, the dataset 2026all was created to include all the apps collected in 2026, including the ones from search result (dataset_2026) and those from direct-lookup (dataset_2026_directlookup). 
The "Matched Dataset" used in the analyses was then created on-the-fly by only keeping the ones in 2026all that appear also in the 2023 dataset. 
To save space on GitHub by removing duplications, the 2026all dataset was not uploaded. 
Instead, the 2026 search result (dataset_2026) and the ones obtained through direct-lookup (dataset_2026_directlookup) were uploaded. Data files of 2026all used in the scripts can be created by simply joining the corresponding file from folders dataset_2026 and dataset_2026_directlookup.

===
The following give details of the files,

all_app_links_2023.parquet, all_app_links_2026_search.parquet, all_app_links_2026_direct.parquet
Files containing the app_link retrieved from the database file for 2023 search results, 2026 search results, and 2026 direct lookup results (notice that the direct lookup result also contains 40 apps that have actually new app_link and hence no match from 2023 and are ignored in the analyses).

dataset_and_cohort_summary.xlsx
gives a detailed breakdown of the composition of the datasets.

perm_lookup.csv
ID -> permission name

perm_types.csv
ID -> permission protection type

category_mapping.csv
headerless two-column category mapping from ID to category name

app_desc_to_parquet.py
the script to retrieve only English description apps from the database-exported csv file and export as a parquet file for all the analyzing scripts to perform the description-related analyses.


===
The following give details of the mapping between the analyzing scripts and the table(s) in the paper,

app_description_analysis.py and database statistics
TABLE 1. Summary of datasets
TABLE 2. Summary of collected apps

app_description_analysis.py
TABLE 3. Collected app snapshots and longitudinal cohorts (2023 - 2026)
TABLE 5. Overall description and thematic changes with fractional category standardization
TABLE 6. Categories with longest and shortest descriptions in 2026
TABLE 7. Largest category-level thematic shifts in search-retrieved snapshots
TABLE 8. Selected individual keyword and phrase transitions across the four themes

category_composition.py
TABLE 4. Largest changes in category composition between the 2023 and 2026 search-retrieved samples

description_survivor_faded.py
TABLE 9. Search Survivors versus Direct-Lookup Faded: baseline and longitudinal differences
TABLE 10. Editing magnitude and thematic shifts conditional on revised descriptions

permission_category_prevalence.py
TABLE 11. Prevalence of Common Permission Requests Across App Categories in the 2026 Search-Retrieved Collection
TABLE 12. Category-Specific Patterns in Location and Network Permission Requests in the 2026 Search-Retrieved Collection

permission_analysis_multitier.py
TABLE 14. Permission footprints and longitudinal changes across app cohorts by protection level
TABLE 15. Selected category-level changes in unique permission counts
TABLE 16. Individual permissions with the largest changes in snapshot prevalence

permission_analysis_multitier.py and ai_permission_category_adjusted.py
TABLE 13. Permission requests in search-retrieved snapshots across protection levels: observed and category-standardized differences

ai_permission_joint_transitions.py and ai_permission_faded_comparison.py
TABLE 17. Association between newly mentioning AI and adding audio or camera permissions among Search Survivors and Direct-Lookup Faded apps (2023 - 2026)

