import re

SLANG = {
 'gk':'tidak','ga':'tidak','gak':'tidak','g':'tidak','nggak':'tidak','ngga':'tidak','enggak':'tidak','tdk':'tidak','tak':'tidak',
 'bgt':'banget','bngt':'banget','yg':'yang','dgn':'dengan','dg':'dengan','utk':'untuk','krn':'karena','karna':'karena',
 'sdh':'sudah','udah':'sudah','udh':'sudah','blm':'belum','blum':'belum','jg':'juga','tp':'tapi','tpi':'tapi',
 'sy':'saya','sya':'saya','lg':'lagi','bgs':'bagus','bgus':'bagus','apk':'aplikasi','aplikasinya':'aplikasi nya',
 'drivernya':'driver nya','dr':'dari','dri':'dari','kalo':'kalau','klo':'kalau','jd':'jadi','jdi':'jadi',
 'sm':'sama','bs':'bisa','bsa':'bisa','trs':'terus','trus':'terus','mksh':'terima kasih','makasih':'terima kasih',
 'terimakasih':'terima kasih','thx':'terima kasih','ok':'oke','okey':'oke','mantab':'mantap','mntap':'mantap'
}

def bersihkan(teks):
    teks = str(teks).lower()
    teks = re.sub(r'http\S+|www\.\S+', ' ', teks)
    teks = re.sub(r'[^a-z\s]', ' ', teks)            # hapus angka, tanda baca, emoji
    teks = re.sub(r'(.)\1{2,}', r'\1', teks)          # baikkk -> baik
    return ' '.join(SLANG.get(k, k) for k in teks.split())

