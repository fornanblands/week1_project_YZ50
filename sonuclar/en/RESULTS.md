# GPT-2 eğitimi

| Ölçüm | Sonuç |
|---|---:|
| Donanım | CPU (float32) |
| Parametre sayısı | 124.475.904 |
| Eğitim süresi | 138,66 saniye |
| Adım sayısı | 100 |
| Eğitimde görülen token | 51.200 |
| Ortalama hız | 369,2 token/s |
| Son adımın eğitim kaybı | 8,0364 |
| Son 20 adımın ortalama kaybı | 7,8749 |
| Başlangıçtaki doğrulama kaybı | 10,9532 |
| Son doğrulama kaybı | 7,7501 |

`fineweb-edu` verisini GPT-2 tokenizer’ıyla 10 parçaya böldüm. Eğitime 18.000.000, doğrulamaya 2.000.000 token ayırdım.

Her doğrulamada aynı 2.048 hedefi kullandım. Ortalama hızı hesaplarken yalnızca eğitim adımlarında geçen süreyi aldım. Örnek üretimi, doğrulama ve kayıt bu süreye dahil değil.

![Eğitim ve doğrulama kayıpları](loss.png)

## HellaSwag

| Model | Doğru / soru | Doğruluk |
|---|---:|---:|
| Eğitilen GPT-2 | 249 / 1.000 | %24,90 |
| OpenAI GPT-2 | 336 / 1.000 | %33,60 |

Her seçenekte yalnızca devam metnini puanladım. Token başına ortalama kaybı en düşük olan şıkkı seçtim. Dört seçenekten rastgele birini seçince beklenen doğruluk %25.

OpenAI GPT-2 bu sorularda 8,70 yüzde puan önde.

Bu eğitimde model 51.200 token gördü. Hazır GPT-2 farklı bir metin derlemi olan WebText üzerinde önceden eğitildi. Günlük bir olayın nasıl devam edeceğini seçmek için sık geçen sözcükleri tanımak tek başına yeterli olmayabilir. Eğitim miktarıyla metin türünün etkilerini bu deneyde ayrı ayrı ölçmedim.

## Metin nasıl değişti?

Her ölçümde aynı başlangıcı ve aynı rastgelelik tohumunu kullandım. Aşağıdaki metinler her adımda üretilen iki örnekten ilki. Ham çıktılar günlükte duruyor.

**Eğitim öncesi · 0 token**

    The first time I anticipatedPast endorsements forgottenoks getting SD Grad hypocritical abdom Feel Steel applyputable 385maker Travis accol leaving840840 senate VCザ Grayson counter senatealso FPS counter Mem undermined HDD capitalists redes MahmocusingINOBack 1840 intimaterices FRI occasional outstandingpostslivious Participants

**25. adım · 12.800 token**

    The first time I,-- for on of in the an in, and that of a, and, more,
    , has that has at,.,
     for�
    
     of on in, that
     for, for, the the The not

**50. adım · 25.600 token**

    The first time I. of ( ('s or to, word of. the the when a. the the Capital.
     the an " firsty't the.
    : it the the or's the the in, is. or. The the about words

**75. adım · 38.400 token**

    The first time I of. In the which, in of by is the the the the the the of the up of of the the in if up one a the be not an a a is for the the� a it the the the a a an or

**100. adım · 51.200 token**

    The first time I the time are� thats of a more to the and the to the the and the for the� the we for on � not of the and the- and the in but the theThe a are the which the a thes they

## Gözlemler

“The first time I” ile başlayan ilk örnekte “anticipatedPast” ve “forgottenoks” gibi birbirine yapışmış parçalar vardı. 25. adımda “of”, “in” ve “the” göze çarpıyor. Son örnekte başlangıcı çıkardıktan sonra tek başına geçen “the” sözcüğünü 14 kez saydım. Kayıp düştü ama model hâlâ cümleyi tamamlayamadı.

En büyük değişim ilk 25 adımda oldu. Doğrulama kaybı bu bölümde 10,9532’den 8,1693’e, sonraki 75 adımda ise 7,7501’e indi. HellaSwag’de 249 doğruyla rastgele seçimin beklenen 250 doğrusuna çok yakınım. İki modelin de doğru yanıtladığı 109 soru var. Yalnız hazır modelin bildiği 227, yalnız yeni modelin bildiği 140 soru var. Aradaki 87 soruluk fark buradan geliyor.
