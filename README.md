# GPT-2 ilk 100 adımda ne öğrendi?

**YZ50 · 12. hafta**

İlk denemede en çok dikkatimi çeken şey, doğrulama kaybı hızla düşerken modelin hâlâ aynı kelimeleri tekrarlaması oldu. “The first time I” diye başlattığım son örnekte, başlangıcı saymazsam “the” tek başına 14 kez geçiyor. HellaSwag’de de 1.000 soruda 249 doğru çıktı. Rastgele işaretleseydim beklenen sayı 250 olacaktı.

[Üç sayfalık deney raporu](Hafta12_Rapor.pdf) grafikleri, örnekleri ve iki modelin farklı yanıt verdiği bir soruyu içeriyor. [Colab defteri](Hafta12_GPT2.ipynb) aynı çalışmayı GPU’da daha uzun süre çalıştırmak için gereken kodu içeriyor. GPU deneyi ayrıca çalıştırılmalı. Buradaki ölçümleri CPU’da aldım.

## Ne ölçtüm?

| Ölçüm | İngilizce | Türkçe |
|---|---:|---:|
| Eğitim verisi | FineWeb-Edu | FineWeb-2, tur_Latn |
| Hazırlanan token | 20.000.000 | 20.000.000 |
| Eğitimde görülen token | 51.200 | 51.200 |
| Eğitim süresi | 138,66 sn | 150,09 sn |
| Ortalama hız | 369,2 token/s | 341,1 token/s |
| Son eğitim kaybı | 8,0364 | 5,0837 |
| Son 20 adımın ortalaması | 7,8749 | 5,8174 |
| İlk doğrulama kaybı | 10,9532 | 10,9656 |
| Son doğrulama kaybı | 7,7501 | 6,0524 |

İki modeli de sıfırdan eğittim. İşlemci AMD EPYC 9V74, hesaplama türü float32. İki çalışmada da sekiz iş parçacığı kullandım. Süreye yalnızca eğitim adımları giriyor. Doğrulama, örnek üretimi ve kayıt işlemleri ayrıca zaman alıyor.

Her dilde 2 milyon tokenlık on dosya var. Baştaki dosyayı doğrulamaya ayırdım. Dosya sınırında kesilen son belgenin devamını eğitim dosyasına taşımadım. Doğrulama sırasında ilk 2.048 hedefi her 25 adımda bir aynı sırayla ölçtüm. Grafiklerde açık mavi çizgi tek tek eğitim adımlarını, koyu mavi çizgi 11 adımlık ortalamayı, turuncu noktalar doğrulama ölçümlerini gösteriyor.

### İngilizce

![İngilizce eğitim ve doğrulama kaybı](sonuclar/en/loss.png)

HellaSwag’in ilk 1.000 doğrulama sorusunda önce eğittiğim modeli, ardından OpenAI GPT-2’yi çalıştırdım. Dört devam cümlesinin her birinde yalnız o cümlenin tokenlarını puanladım. Ortalama kaybı en düşük olan cevabı seçtim.

| Model | Doğru | Doğruluk (acc_norm) |
|---|---:|---:|
| Eğittiğim GPT-2 | 249 / 1.000 | %24,9 |
| OpenAI GPT-2 | 336 / 1.000 | %33,6 |

Hazır GPT-2’nin **87 doğru fazlası** var. Bu, **8,7 yüzde puanlık** bir fark. Örneğin 78. soruda kadın giysinin iki tarafını ütülüyor. Hazır model, kadının ütüyü kenara bıraktığı devamı seçiyor. Benim modelim ise kadının kollarını kavuşturduğu ve giysinin kaybolduğu şıkkı seçiyor. Kısa eğitim sık geçen kelimeleri tahmin etmeye yetmiş görünüyor. Olayların sırasını öğrenmek daha fazla örnek gerektirebilir. Hazır model WebText üzerinde çok daha uzun süre eğitildi. Veri miktarıyla metin türünün etkisini bu deneyden tek tek çıkarmak mümkün değil.

[İngilizce örnekleri ve ayrıntılı ölçümleri aç](sonuclar/en/RESULTS.md)

### Türkçe

![Türkçe eğitim ve doğrulama kaybı](sonuclar/tr/loss.png)

Türkçe için başlangıç metni olarak “Türkiye'nin en” ifadesini kullandım. İlk örnekte “bathroomperedByte” gibi İngilizce parçalar çıktı. 75. adımda “ve” ve “gol” seçilebiliyor. Son örnekte “küşanmak” gibi Türkçe bir fiile benzeyen ama anlamlı olmayan parçalar var.

Türkçe doğrulama metninde modelin tahmin maliyeti bayt başına 3,959 bit, hazır GPT-2’ninki ise 3,012 bit oldu. İkinci ölçümde üç cümleden sonra gelen gerçek cümleyi, aynı belgenin ilerleyen bölümlerinden alınmış üç seçenekle birlikte sundum. Eğittiğim model 100 sorunun 28’ini, hazır model 39’unu bildi. Sorular otomatik üretildiği için birden fazla devam makul olabilir. Bu puanları İngilizce HellaSwag ile karşılaştırmadım.

[Türkçe örnekleri ve ayrıntılı ölçümleri aç](sonuclar/tr/RESULTS.md)

## Colab’da çalıştırma

1. [Colab](https://colab.research.google.com/) üzerinden defteri aç. Çalışma zamanı türünü T4 GPU olarak seç. Betikler defterin içinde, ayrı bir depo gerekmiyor.
2. İlk hücrede süreyi ayarla. Varsayılan süre 60 dakika. Ek çalışma için `TURKCE = True` seçersen ayrıca bir Türkçe model eğitilir. Hücreleri sırayla çalıştır.
3. Son hücre grafiklerle birlikte günlükleri ve sonuçları ZIP olarak indirir. İstersen kendi gözlemlerini aynı hücrede ekle. Oturum kapanınca kayıtların silinmemesi için arşivi sakla. Ağırlıkları da saklamak istersen her modelin `ckpt.pt` dosyasını ayrıca indir.

GPU ayarında dizi uzunluğu 1.024, küçük parti boyutu 4 ve gradyan biriktirme sayısı 8. Adım başına 32.768 token düşüyor. Bellek hatasında ilk hücrede yeni bir deney adı verip `BATCH = 2` seç. Gradyan biriktirme sayısı otomatik olarak 16 olur. Düşük bellek için derleme başlangıçta kapalı. Aynı oturumda bir kesinti olursa aynı ayarlarla eğitim hücresini yeniden çalıştır.

## Kısa CPU deneyini tekrarlama

Python 3.12 ve PyTorch ile çalıştırdım. Aşağıdaki komutları proje klasöründe çalıştır. İlk çalıştırma internet bağlantısı gerektirir. Önceden alınmış ölçümler `sonuclar/` altında kalır. Yeni eğitim `runs/` altına yazılır.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
export OMP_NUM_THREADS=8
python prepare_data.py --source fineweb-edu --out data/en --tokens 20000000 --shard-size 2000000
python train.py --device cpu --data data/en --out runs/en --batch-size 4 --seq-len 128 --grad-accum 1 --max-steps 100 --warmup-steps 10 --lr 0.0003 --eval-every 25 --val-batches 4 --prompt "The first time I"
python hellaswag.py --ckpt runs/en/ckpt.pt --limit 1000 --batch-size 8 --device cpu
python hellaswag.py --hf gpt2 --limit 1000 --batch-size 8 --device cpu --out runs/en/hellaswag_gpt2.json
python report.py runs/en
```

Türkçe deneyini de aynı eğitim ayarlarıyla tekrarlayabilirsin.

```bash
python prepare_data.py --source fineweb2-tr --out data/tr --tokens 20000000 --shard-size 2000000
python train.py --device cpu --data data/tr --out runs/tr --batch-size 4 --seq-len 128 --grad-accum 1 --max-steps 100 --warmup-steps 10 --lr 0.0003 --eval-every 25 --val-batches 4 --prompt "Türkiye'nin en"
python turkish_eval.py --ckpt runs/tr/ckpt.pt --data data/tr --limit 100 --bpb-tokens 16384 --batch-size 2 --device cpu
python turkish_eval.py --hf gpt2 --data data/tr --limit 100 --bpb-tokens 16384 --batch-size 2 --device cpu --out runs/tr/turkish_eval_gpt2.json
python report.py runs/tr
```

Eğitim yarım kalırsa ilgili eğitim komutuna `--resume` ekle. Farklı bir deneye başlarken yeni çıktı klasörü kullan. Bir klasöre `yorum.md` eklersen rapor bu notları da alır.

## Kod ve ölçüm kayıtları

- `prepare_data.py` GPT-2 sözlüğüyle metni tokenlara ayırır. `dataloader.py` diskteki parçalardan girdi ve bir token kaydırılmış hedefleri okur.
- `model.py` 12 katmanlı, 12 dikkat başlıklı ve 768 boyutlu GPT-2’yi tanımlar. Eğitimde sözlük matrisi 50.304 satıra tamamlandığı için 124.475.904 parametre var. Örnek üretirken ve şıkları puanlarken yalnızca gerçek 50.257 token kullanılır.
- `train.py` eğitim sırasında kayıpları, örnekleri ve süreleri yazar. `utils.py` cihaz seçimi ve model yükleme gibi ortak işlemleri içerir.
- `hellaswag.py` ve `turkish_eval.py` ölçümleri yapar. `report.py` aynı soruların aynı sırayla kullanıldığını kontrol edip grafiği ve sonuç raporunu hazırlar. `test_all.py` içinde 16 test var.
- Eğitim günlüklerinde adım numaraları sıfırdan başlar. Doğrulama ve metin örneklerindeki sayı, o ana kadar tamamlanan adım sayısıdır.
- Her dilin sonuç klasöründe `log.jsonl`, `summary.json`, `veri.json`, puanlar, model tahminleri ve doğru cevaplar var. Ölçüm dosyalarındaki yollar deney sırasındaki yerel yolları gösteriyor. Kayıtlı sonuçları incelemek için ağırlıkları indirmek gerekmiyor.
- `python kontrol.py` arşivdeki günlüklerden hızları, son kayıpları ve cevaplardan doğrulukları yeniden hesaplar. Bu kontrol yalnızca Python standart kütüphanesini kullanır.

## Kaynaklar

- [Andrej Karpathy, Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU&t=11421s) ve [build-nanogpt](https://github.com/karpathy/build-nanogpt). Model ve eğitim döngüsü bu çalışmaya dayanıyor.
- [FineWeb-Edu, sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) ve [FineWeb-2, tur_Latn](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
- [HellaSwag veri kümesi](https://huggingface.co/datasets/Rowan/hellaswag), [makale](https://arxiv.org/abs/1905.07830) ve [OpenAI GPT-2 ağırlıkları](https://huggingface.co/openai-community/gpt2)
