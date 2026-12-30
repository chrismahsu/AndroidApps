# AndroidApps
Contains the files for Android App privacy quantification. The following lists the files inside the dataset folder, which contains the data collected in 2023.
  

### app details ordered all apps 20230213 wcl.csv
csv table storing the description of the crawled apps; in zip format
|app_link|app_version|CHAR_LENGTH(app_description)|app_description|
|-----:|-----------|--|--|
  
  
### app category ordered all apps 20230213.csv
csv table storing the category of the app (an app may belong to more than one category)
|app_link|category|
|--|--|
  
  
### app name table ordered all apps 20230213.csv
csv table storing the name and creator of an app
|app_link|app_name|app_creator|
|--|--|--|
  
  
### category details ordered all apps 20230213.csv
csv table storing the name of each category
|category|category_description|
|--|--|
  
  
### app permissions ordered all apps 20230213.csv
csv table storing the permission request of an app (with the corresponding version); in zip format
|app_link|app_version|permission|
|--|--|--|
  
  
### permission list ordered 317 20230213.csv
csv table storing the category and description (as on Google Play store) of each permission
|permission|permission_category|permission_description|
|--|--|--|
  
  
### permission list ordered 317 with description highlighted dangerous.xlsx
Manual mapping between permission and the corresponding permission (as in AndroidManifest.xml), together with the more detailed description (from various sources), and decision rationale. 
It also includes the statistics of number of apps requesting each permission.
  
  
### Raw_Dataset.zip
A set of labeled permission requests, grouped by permission ID. 
1 means permission request is justified, 0 means not justified, 5 (if exists) means uncertain.

### Folders dataset_2026 and dataset_2026_matched
The files inside the dataset_2026 folder are the ones collected similarly in 2026 (i.e., still search-based), while the ones inside the dataset_2026_directlookup contain the apps retrieved through direct-lookup of app_link returned in 2023 (but omitted by the 2026 search results). Notice that the files also included 40 apps that actually have the link changed in 2026 so that there is no matching in 2023, and are ignored in the analyses).

### Folder script_2026_revised
The folder contain scripts that perform the analyses in a submitting paper.
