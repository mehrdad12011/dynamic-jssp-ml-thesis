# راهنمای انتشار مخزن در GitHub

این بسته از نظر ساختار فایل‌ها آماده انتشار است. برای ساخت مخزن عمومی در حساب خود:

1. وارد حساب خود در GitHub شوید و گزینه **New repository** را انتخاب کنید.
2. نام پیشنهادی مخزن: `dynamic-jssp-ml-thesis`
3. گزینه **Public** را انتخاب کنید.
4. گزینه‌های افزودن README، فایل `.gitignore` یا License را در زمان ایجاد مخزن فعال نکنید؛ این فایل‌ها در بسته حاضر وجود دارند.
5. مخزن را ایجاد کنید و ZIP را در رایانه خود از حالت فشرده خارج کنید.
6. در پوشه استخراج‌شده، PowerShell یا Git Bash را باز کنید و دستورات زیر را اجرا کنید. به‌جای `YOUR_GITHUB_USERNAME` نام کاربری واقعی GitHub خود را قرار دهید:

```bash
git init
git add .
git commit -m "Initial release of thesis code and data"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/dynamic-jssp-ml-thesis.git
git push -u origin main
```

7. پس از اتمام بارگذاری، نشانی مخزن به شکل زیر خواهد بود:

`https://github.com/YOUR_GITHUB_USERNAME/dynamic-jssp-ml-thesis`

8. نشانی را در یک پنجره مرور خصوصی/ناشناس باز کنید. اگر بدون ورود به حساب محتویات مخزن دیده شد، دسترسی عمومی تأیید شده است.

**نکات امنیتی:** رمز عبور یا توکن GitHub را در گفتگو ارسال نکنید. اگر Git درخواست احراز هویت کرد، از پنجره رسمی Git Credential Manager یا روش احراز هویت رسمی GitHub استفاده کنید. فایل‌های `.py`، داده benchmark و خروجی‌ها در این بسته قرار دارند؛ فایل‌های مدل قدیمی و حجیم که برای بازتولید آزمایش لازم نیستند عمداً وارد مخزن نشده‌اند.
