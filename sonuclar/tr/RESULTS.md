# GPT-2 eğitimi

| Ölçüm | Sonuç |
|---|---:|
| Donanım | CPU (float32) |
| Parametre sayısı | 124.475.904 |
| Eğitim süresi | 150,09 saniye |
| Adım sayısı | 100 |
| Eğitimde görülen token | 51.200 |
| Ortalama hız | 341,1 token/s |
| Son adımın eğitim kaybı | 5,0837 |
| Son 20 adımın ortalama kaybı | 5,8174 |
| Başlangıçtaki doğrulama kaybı | 10,9656 |
| Son doğrulama kaybı | 6,0524 |

`fineweb2-tr` verisini GPT-2 tokenizer’ıyla 10 parçaya böldüm. Eğitime 18.000.000, doğrulamaya 2.000.000 token ayırdım.

Her doğrulamada aynı 2.048 hedefi kullandım. Ortalama hızı hesaplarken yalnızca eğitim adımlarında geçen süreyi aldım. Örnek üretimi, doğrulama ve kayıt bu süreye dahil değil.

![Eğitim ve doğrulama kayıpları](loss.png)

## Türkçe değerlendirme

Bayt başına bit hesabında ayraçlar çıkarılınca 16.375 hedef kaldı. Daha düşük değer, modelin aynı metni daha iyi tahmin ettiğini gösterir.

| Model | Doğru / soru | Doğruluk | Bit/bayt |
|---|---:|---:|---:|
| Eğitilen GPT-2 | 28 / 100 | %28,00 | 3,959 |
| OpenAI GPT-2 | 39 / 100 | %39,00 | 3,012 |

Her seçenekte yalnızca devam metnini puanladım. Token başına ortalama kaybı en düşük olan şıkkı seçtim. Dört seçenekten rastgele birini seçince beklenen doğruluk %25.

OpenAI GPT-2 bu sorularda 11,00 yüzde puan önde.

Üç cümleyi izleyen gerçek cümleyi, aynı belgenin ilerleyen bölümlerinden alınan üç seçenekle karşılaştırdım. Bazı seçenekler de metne uyabilir. Bu testin puanı İngilizce HellaSwag puanıyla doğrudan karşılaştırılamaz.

## Metin nasıl değişti?

Her ölçümde aynı başlangıcı ve aynı rastgelelik tohumunu kullandım. Aşağıdaki metinler her adımda üretilen iki örnekten ilki. Ham çıktılar günlükte duruyor.

**Eğitim öncesi · 0 token**

    Türkiye'nin en bathroomperedByte 2012 MachineAg shops overload Representative foe ChinittonittonOpening distributingtrack351351 neuron neuron guidelines work provincial <[ undermined exponentially Lor proponent Cyberencers conceptions tremendous rapt Erie playsconnected bathroom BY Seriouslyagement assembleOpeningemen plotteddx Jong occasionalrices

**25. adım · 12.800 token**

    Türkiye'nin enı gl �ğ d,.airak dyaklarılıakırıimıiy arlarırylerüklar yıniküçırık
     dum

**50. adım · 25.600 token**

    Türkiye'nin enilerğmaninei küinadılarışaşarı Tşarışurt)adlıkmanlerğığine veaçülı kı.ler,n

**75. adım · 38.400 token**

    Türkiye'nin en.eken ve velelüylakme yüşiş. ylerıküşlarileası.,. gol. kantındin yerındılı veik

**100. adım · 51.200 token**

    Türkiye'nin en
     � ytir danücaku
    i i gülışüşırasiz �i küşanmak ve öz k yındındılütla

## Gözlemler

“Türkiye'nin en” başlangıcından sonra ilk örnekte “bathroomperedByte” çıkıyor. 25. adımda “ları” ve “lar” gibi parçalar, 75. adımda “ve” ve “gol” gibi tek başına okunabilen sözcükler gördüm. Son örnekteki “küşanmak” bir fiil gibi bitse de cümlenin anlamlı bir devamı yok.

100 sorunun 28’inde gerçek devamı buldum. Rastgele seçimde ortalama 25 doğru beklediğim için üç soruluk farktan güçlü bir sonuç çıkarmam. Cümleleri otomatik ayırmak da hataya açık. Bir sonraki denemede birden çok cevabı makul görünen soruları önce elle elerdim.
