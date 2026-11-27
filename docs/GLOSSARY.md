# Atamalar lug'ati

**NDCG@10** — tavsiya ro'yxatining birinchi 10 ta o'rnida kerakli mahsulotlar qanchalik yuqorida turganini o'lchaydi (0 dan 1 gacha). Bizda: score = 0.7·NDCG u2i + 0.3·NDCG i2i.

**recall** — foydalanuvchi keyin haqiqatan qiziqqan mahsulotlarning qanchasini ro'yxatimiz topa olganini ko'rsatadi. Masalan, `u2i_recall_new_items` yangi mahsulotlar bo'yicha topilgan ulushni o'lchaydi.

**u2i (user-to-item)** — har bir foydalanuvchiga 10 ta mahsulot tavsiya qilish. Bizda ro'yxat `raw.test_users` dagi foydalanuvchilar uchun tuziladi.

**i2i (item-to-item)** — har bir mahsulot uchun 10 ta o'xshash mahsulot topish. Ro'yxat `raw.test_items` dagi mahsulotlar uchun tuziladi, yangilari ham kiradi.

**content-based** — tavsiya mahsulotning o'z mazmuniga (sarlavha, kategoriya, brend, rang, jins, material, narx) qarab beriladi, boshqa odamlarning xatti-harakatiga emas. Shuning uchun tarixi yo'q yangi mahsulotga ham ishlaydi.

**TF-IDF** — matndagi so'zga og'irlik beradi: bitta mahsulotda ko'p uchraydigan, lekin hamma joyda takrorlanmaydigan so'zlar muhimroq. Bizda `config.yaml` da `word_weighting: tfidf`.

**BM25** — TF-IDF ga o'xshash, lekin matn uzunligini va so'z takrorini yumshoqroq hisobga oladigan usul. Loyihada TF-IDF bilan solishtirilgan (`word_weighting: bm25`).

**char n-gram** — so'zni 3–5 ta harfli bo'laklarga bo'lib o'qiydi. Imlo xatosi va turli yozilish (masalan, o'/g' apostroflari) bo'lsa ham o'xshash so'zlar topiladi.

**vektor va kosinus o'xshashlik** — har bir mahsulot sonlar ro'yxati (vektor) bilan tasvirlanadi. Ikki vektor orasidagi burchak kosinusi 1 ga qancha yaqin bo'lsa, mahsulotlar shuncha o'xshash. Bizda: `cos = w_text·cos_text + w_struct·cos_struct`.

**cold-start** — tarixi yo'q yoki juda kam foydalanuvchi (`cold_threshold: 3`: 3 ta va undan kam event) yoki yangi mahsulot uchun ham tavsiya berish muammosi. Bizda sovuq foydalanuvchilarga o'z segmentidagi mashhur mahsulotlar beriladi.

**yangi mahsulotlar kvotasi** — har bir u2i ro'yxatida kamida bir nechta yangi mahsulot bo'lishi kafolatlanadi (`new_items_quota: 1`). Bo'lmasa, yangilar tarixi yo'qligi uchun hech qachon chiqmay qolardi.

**co-view (birga ko'rilgan)** — bir sessiyada birga ko'rilgan mahsulotlar juftligi. i2i da kontent o'xshashligiga qo'shiladi (`w_coview`); REPORT'ga ko'ra, bu va mashhurlik i2i ni 0.137 dan 0.196 gacha oshirgan.

**mashhurlik (popularity)** — oxirgi paytda mahsulot qanchalik ko'p ko'rilgani. Modelga kichik og'irlik bilan qo'shiladi (`w_pop`). Yangi mahsulotlarga kategoriyaning o'rtacha mashhurligi × koeffitsient beriladi.

**offline validatsiya** — modelni o'quv ma'lumotida qurib, oxirgi 14 kunni "yashirib" tekshirish. Topshirish limitini sarflamaydi (`python -m src.evaluate`). Natijasi leaderboard bilan to'liq mos kelmaydi (REPORT, 3-bo'lim).

**raund** — baza kunlar bo'yicha yangilanadi: `as_of` gacha ma'lumot ochiq, keyingi 14 kun yashirin va shu kunlarda baholanadi. Yangi raundda tavsiyalarni qaytadan qurish kerak.

**`score_run`** — tavsiyalarimizni baholaydigan `eval.score_run(run_id)` funksiyasi. Kuniga 10 martadan ko'p chaqirib bo'lmaydi, shuning uchun uni faqat ML engineer ishlatadi.

**takrorlanuvchanlik (reproducibility)** — bir xil kod boshqa kompyuterda ham bir xil natija beradi. Buni `python -m src.repro` tekshiradi (sintetik ma'lumotda score 0.3253).
