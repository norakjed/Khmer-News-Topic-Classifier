# Error analysis (test set, 471 articles)

## Errors per model

| model | errors | error_rate |
|---|---|---|
| Logistic regression | 36 | 7.6% |
| Linear SVM | 35 | 7.4% |
| ANN (MLP) | 34 | 7.2% |

- Articles misclassified by **all three** models: 31
- Misclassified by exactly one model: 4
- Correct for all three models: 432

## Most frequent confusions (true -> predicted)

| true | predicted | Logistic regression | Linear SVM | ANN (MLP) | total |
|---|---|---|---|---|---|
| politics | economy | 5.0 | 4.0 | 5.0 | 14.0 |
| economy | technology | 4.0 | 5.0 | 4.0 | 13.0 |
| technology | entertainment | 3.0 | 4.0 | 4.0 | 11.0 |
| entertainment | politics | 4.0 | 3.0 | 3.0 | 10.0 |
| entertainment | technology | 4.0 | 3.0 | 2.0 | 9.0 |
| entertainment | sports | 3.0 | 3.0 | 3.0 | 9.0 |
| technology | economy | 3.0 | 3.0 | 3.0 | 9.0 |
| society_health | entertainment | 3.0 | 3.0 | 3.0 | 9.0 |

## Error rate by source

| source | articles | Logistic regression | Linear SVM | ANN (MLP) |
|---|---|---|---|---|
| cen | 198 | 7.1% | 7.1% | 7.1% |
| dap-news | 249 | 8.8% | 8.4% | 8.0% |
| kampucheathmey | 24 | 0.0% | 0.0% | 0.0% |

## Wrong vs correct: mixed Khmer-English text, length, confidence

Latin-letter share = Latin letters / (Latin + Khmer letters). SVM confidence is a softmax of its margins (not calibrated).

| model | group | articles | mean Latin-letter share | share with >10% Latin | median length (chars) | mean confidence |
|---|---|---|---|---|---|---|
| Logistic regression | correct | 435 | 3.1% | 8.3% | 1772 | 0.90 |
| Logistic regression | wrong | 36 | 1.5% | 0.0% | 2103 | 0.64 |
| Linear SVM | correct | 436 | 2.9% | 8.0% | 1771 | 0.53 |
| Linear SVM | wrong | 35 | 3.1% | 2.9% | 2107 | 0.34 |
| ANN (MLP) | correct | 437 | 3.0% | 8.0% | 1771 | 0.96 |
| ANN (MLP) | wrong | 34 | 2.7% | 2.9% | 2146 | 0.78 |

## Articles that all three models get wrong (up to 15)

Read these to judge whether the model or the website label is wrong (labels are website sections, see docs/class_guide.md).

| id | source | label | pred_logreg | pred_svm | pred_ann | latin_share | title |
|---|---|---|---|---|---|---|---|
| cen_913456 | cen | entertainment | sports | sports | sports | 0.0119 | ស្វាគមន៍ក្រុមកីឡាបាល់ទះបុរសជម្រើសជាតិកម្ពុជា នាំយកពានរង្វាន់ជើងឯកអាស៊ាន SEA V-CU |
| dap_322196 | dap-news | entertainment | technology | technology | technology | 0.0446 | TikTok ជួយអ្នកបង្កើតមាតិកាឱ្យស្វែងយល់ ពីវិធានរបស់ខ្លួនជាមួយនឹងការធ្វើបច្ចុប្បន្ន |
| cen_906027 | cen | entertainment | politics | politics | politics | 0.0 | សម្តេចធិបតី ហ៊ុន ម៉ាណែត ចេញសេចក្តីសម្រេចទទួលស្គាល់ សមាសភាពគណៈកម្មាធិការប្រតិបត្ត |
| cen_931130 | cen | politics | economy | economy | economy | 0.0045 | សេចក្តីព្រាងរបាយការណ៍វឌ្ឍនភាពការងារស្តីពីការអនុវត្តវិធានការកែទម្រង់មុតស្រួចជាកញ្ |
| dap_426562 | dap-news | technology | economy | economy | economy | 0.0057 | ប៊ី.អាយ.ស៊ី. ម៉ាឃីត បើកសិក្ខាសាលាពិសេសស្តីអំពី ចំណេះដឹងហិរញ្ញវត្ថុសម្រាប់សហគ្រិន |
| cen_891767 | cen | entertainment | politics | politics | politics | 0.0005 | ផ្ទាំងគំនូរ“សិល្បៈដើម្បីសន្តិភាព”ដែលរៀបចំឡើងនេះ បានបង្ហាញឱ្យឃើញពីសកម្មភាពដ៏សាហាវ |
| cen_848385 | cen | entertainment | sports | sports | sports | 0.0132 | ការប្រកួតកីឡាតេក្វាន់ដូ ITF ជ្រើសរើសជើងឯកអាស៊ីអាគ្នេយ៍លើកទី២ |
| cen_917092 | cen | technology | entertainment | entertainment | entertainment | 0.0278 | លោកជំទាវបណ្ឌិតសភាចារ្យ ភឿង សកុណា ៖ សិល្បករ សិល្បការិនី រៀមច្បង បានលះបង់កម្លាំងកា |
| cen_812757 | cen | entertainment | technology | technology | technology | 0.0 | ក្រសួងវប្បធម៌និងវិចិត្រសិល្បៈ ប្រគល់បទចម្រៀងចំនួន៤២បទជូនលោកស្រី សូ សាវឿន ដើម្បីទ |
| dap_592394 | dap-news | entertainment | economy | economy | economy | 0.0458 | ការប្រារព្ធពិធីទិវាពលកម្មអន្តរជាតិ ព្រមជាមួយបុណ្យតន្ត្រីនិងទឹក 2026 នឹងមានការផ្ត |
| dap_237393 | dap-news | technology | entertainment | entertainment | entertainment | 0.0 | សមត្ថកិច្ចនគរបាលជំនាញ មកកំពុងតែតាមស្វែងរកចាប់ខ្លួន ឃាតករដែលបានរំលោភ និង សម្លាប់ក |
| dap_443552 | dap-news | technology | economy | economy | economy | 0.0081 | ក្រសួងបរិស្ថាន ជំរុញឱ្យរោងចក្រសហគ្រាសបំពាក់ឧបករណ៍ស្វ័យត្រួតពិនិត្យ តាមដានការបញ្ច |
| dap_285033 | dap-news | economy | technology | technology | technology | 0.0316 | ១០ឆ្នាំដ៏អស្ចារ្យ ៖ វិមាត្រចំនួន១០ របស់ប្រទេសចិន |
| cen_927543 | cen | politics | economy | economy | economy | 0.0122 | សម្តេចធិបតី ៖ សហគ្រាសធុនមីក្រូ តូច និងមធ្យម គឺជា «ឆ្អឹងខ្នងនៃសេដ្ឋកិច្ចជាតិ» និង |
| cen_408523 | cen | technology | economy | economy | economy | 0.0 | ចិនស្នើចូលរួមកិច្ចព្រមព្រៀងដៃគូសេដ្ឋកិច្ចឌីជីថលជាមួយប្រទេសក្នុងតំបន់ |
