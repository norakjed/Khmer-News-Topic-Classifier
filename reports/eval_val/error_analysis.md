# Error analysis (val set, 471 articles)

## Errors per model

| model | errors | error_rate |
|---|---|---|
| Logistic regression | 50 | 10.6% |
| Linear SVM | 46 | 9.8% |
| ANN (MLP) | 49 | 10.4% |

- Articles misclassified by **all three** models: 45
- Misclassified by exactly one model: 4
- Correct for all three models: 419

## Most frequent confusions (true -> predicted)

| true | predicted | Logistic regression | Linear SVM | ANN (MLP) | total |
|---|---|---|---|---|---|
| politics | economy | 9.0 | 9.0 | 8.0 | 26.0 |
| entertainment | technology | 5.0 | 5.0 | 5.0 | 15.0 |
| economy | technology | 5.0 | 5.0 | 5.0 | 15.0 |
| technology | economy | 5.0 | 4.0 | 4.0 | 13.0 |
| entertainment | economy | 5.0 | 3.0 | 5.0 | 13.0 |
| entertainment | sports | 4.0 | 4.0 | 4.0 | 12.0 |
| technology | politics | 3.0 | 3.0 | 3.0 | 9.0 |
| technology | society_health | 2.0 | 2.0 | 2.0 | 6.0 |

## Error rate by source

| source | articles | Logistic regression | Linear SVM | ANN (MLP) |
|---|---|---|---|---|
| cen | 197 | 10.7% | 9.1% | 10.2% |
| dap-news | 250 | 11.6% | 11.2% | 11.6% |
| kampucheathmey | 24 | 0.0% | 0.0% | 0.0% |

## Wrong vs correct: mixed Khmer-English text, length, confidence

Latin-letter share = Latin letters / (Latin + Khmer letters). SVM confidence is a softmax of its margins (not calibrated).

| model | group | articles | mean Latin-letter share | share with >10% Latin | median length (chars) | mean confidence |
|---|---|---|---|---|---|---|
| Logistic regression | correct | 421 | 2.7% | 6.4% | 1742 | 0.88 |
| Logistic regression | wrong | 50 | 4.2% | 8.0% | 2827 | 0.67 |
| Linear SVM | correct | 425 | 2.7% | 6.4% | 1753 | 0.51 |
| Linear SVM | wrong | 46 | 4.4% | 8.7% | 2283 | 0.36 |
| ANN (MLP) | correct | 422 | 2.6% | 6.4% | 1749 | 0.95 |
| ANN (MLP) | wrong | 49 | 4.3% | 8.2% | 2351 | 0.79 |

## Articles that all three models get wrong (up to 15)

Read these to judge whether the model or the website label is wrong (labels are website sections, see docs/class_guide.md).

| id | source | label | pred_logreg | pred_svm | pred_ann | latin_share | title |
|---|---|---|---|---|---|---|---|
| cen_914520 | cen | economy | technology | technology | technology | 0.1449 | Telegram ប្រកាសថា កម្មវិធីរបស់ខ្លួនត្រូវបានដាក់បញ្ចូលឡើងវិញលើ App Store របស់ App |
| dap_316542 | dap-news | technology | politics | politics | politics | 0.0 | កម្ពុជា គាំទ្រសំណើរ១២ ចំណុចរបស់ចិន ក្នុងការស្វែងរកសន្តិភាព បញ្ចប់សង្គ្រាមនៅអ៊ុយក |
| dap_217502 | dap-news | entertainment | sports | sports | sports | 0.0055 | Beijing 2022, ទីក្រុងប៉េកាំង បានត្រៀមខ្លួនរួចហើយ ! |
| cen_927777 | cen | politics | economy | economy | economy | 0.0035 | របាយការណ៍ស្តីពីការវាយតម្លៃស្ថានភាពម៉ាក្រូសេដ្ឋកិច្ច ៩ខែ ឆ្នាំ២០២៦ និងការកែសម្រួល |
| cen_924446 | cen | politics | economy | economy | economy | 0.0379 | ចៃកា និងរដ្ឋមន្ត្រីក្រសួងសាធារណការ ចុះហត្ថលេខាលើកំណត់ត្រានៃការពិភាក្សា (Record o |
| cen_927784 | cen | politics | economy | economy | economy | 0.0 | សេចក្តីព្រាងច្បាប់ស្តីពីហិរញ្ញវត្ថុសម្រាប់ការគ្រប់គ្រងឆ្នាំ២០២៧ បានឆ្លងកិច្ចប្រជ |
| cen_926616 | cen | entertainment | sports | sports | sports | 0.1575 | ក្រុមជើងខ្លាំងដែលមានសង្ឃឹមឡើងទៅវគ្គចាញ់ធ្លាក់ប្រចាំព្រឹត្តិការណ៍ World Champions |
| dap_16378 | dap-news | entertainment | technology | technology | technology | 0.0841 | OPPO គ្រោងវិនិយោគ ទឹកប្រាក់ 7 កោដិដុល្លារ អាមេរិក ក្នុងការបង្កើត និងអភិវឌ្ឍន៍ ប្ |
| cen_928372 | cen | politics | economy | economy | economy | 0.0031 | ឯកឧត្តមអភិបាល ឃួង ស្រេង ចូលរួមក្នុងវេទិកាសេដ្ឋកិច្ចសរទៈរដូវ ឆ្នាំ២០២៦ ក្រោមប្រធា |
| dap_288673 | dap-news | technology | economy | economy | economy | 0.0186 | គណៈកម្មាធិការសេដ្ឋកិច្ច និងធុរកិច្ចឌីជីថល រៀបចំផ្សព្វផ្សាយស្តីពី វេបផតថលសម្រាប់ធ |
| dap_19842 | dap-news | entertainment | society_health | society_health | society_health | 0.0554 | ចូរធ្វើការបន្ធូរអារម្មណ៍ ជាមួយចម្រៀង មុនពេលចូលគេង |
| dap_598294 | dap-news | politics | economy | economy | economy | 0.0029 | លោកបណ្ឌិត កៅ ថាច អញ្ជើញជួបសំណេះសំណាលនិងសួរសុខទុក្ខប្រជាកសិករនៅស្រុកស្អាង ខេត្តកណ |
| dap_254254 | dap-news | technology | economy | economy | economy | 0.067 | គណៈប្រតិភូក្រុមហ៊ុន Axiata Group Berhad និង ក្រសួងប្រៃសណីយ៍និងទូរគមនាគមន៍ ជួបពិភ |
| cen_769965 | cen | entertainment | sports | sports | sports | 0.0076 | ក្បួនដង្ហែប្រតិភូកីឡាកម្ពុជាក្នុង Paris Olympic Games 2024 នៅប្រទេសបារាំង |
| dap_255718 | dap-news | entertainment | economy | economy | economy | 0.0452 | ក្រុមហ៊ុនអាកាសចរណ៍ថៃ វៀតចេត សូមណែនាំពីកញ្ចប់ហោះហើរពិសេស ‘Phnom Penh Power Pack’ |
